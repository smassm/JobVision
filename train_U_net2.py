import torchvision.transforms.functional as TF
import random
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split, Dataset
from tqdm import tqdm
import cv2
import numpy as np
from torchvision.transforms import InterpolationMode

# --- Set random seed for reproducibility ---
torch.manual_seed(42)
random.seed(42)

# --- Dataset ---
class TapeDataset(Dataset):
    def __init__(self, image_dir, mask_dir, img_size=256, augment=False):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.img_size = img_size
        self.images = sorted(os.listdir(image_dir))
        self.augment = augment

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]

        img_path = os.path.join(self.image_dir, img_name)
        mask_path = os.path.join(self.mask_dir, img_name.replace(".jpg", ".png"))

        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(mask_path, 0)
        mask = mask // 255  # 0/255 → 0/1

        # Resize first
        image = cv2.resize(image, (self.img_size, self.img_size))
        mask = cv2.resize(mask, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)

        # Convert to PIL for torchvision transforms
        image = TF.to_pil_image(image)
        mask = TF.to_pil_image(mask)

        if self.augment:

            # -------- Geometric (image + mask) --------
            if random.random() > 0.5:
                image = TF.hflip(image)
                mask = TF.hflip(mask)

            if random.random() > 0.5:
                image = TF.vflip(image)
                mask = TF.vflip(mask)

            if random.random() > 0.5:
                angle = random.uniform(-15, 15)
                image = TF.rotate(image, angle, interpolation=InterpolationMode.BILINEAR)
                mask = TF.rotate(mask, angle, interpolation=InterpolationMode.NEAREST)
            # -------- Color (image only) --------
            if random.random() > 0.5:
                image = TF.adjust_brightness(image, random.uniform(0.6, 1.4))

            if random.random() > 0.5:
                image = TF.adjust_contrast(image, random.uniform(0.6, 1.4))

            if random.random() > 0.5:
                image = TF.adjust_saturation(image, random.uniform(0.6, 1.4))

            if random.random() > 0.5:
                image = TF.adjust_hue(image, random.uniform(-0.1, 0.1))

        # Convert to tensor
        image = TF.to_tensor(image)  # automatically /255
        mask = torch.tensor(np.array(mask)).long()

        return image, mask

# --- U-Net model ---
class UNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=2,features = [32, 64, 128, 256]):
        super(UNet, self).__init__()
        self.downs = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.pool = nn.MaxPool2d(2)

        # Encoder
        for feature in features:
            self.downs.append(self.conv_block(in_channels, feature))
            in_channels = feature

        # Bottleneck
        self.bottleneck = self.conv_block(features[-1], features[-1]*2)

        # Decoder
        for feature in reversed(features):
            self.ups.append(nn.ConvTranspose2d(feature*2, feature, kernel_size=2, stride=2))
            self.ups.append(self.conv_block(feature*2, feature))

        # Final output layer
        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def conv_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        skip_connections = []

        # Encoder
        for down in self.downs:
            x = down(x)
            skip_connections.append(x)
            x = self.pool(x)

        # Bottleneck
        x = self.bottleneck(x)
        skip_connections = skip_connections[::-1]

        # Decoder
        for idx in range(0, len(self.ups), 2):
            x = self.ups[idx](x)
            skip_connection = skip_connections[idx//2]

            if x.shape != skip_connection.shape:
                x = F.interpolate(x, size=skip_connection.shape[2:])

            x = torch.cat((skip_connection, x), dim=1)
            x = self.ups[idx+1](x)

        return self.final_conv(x)

# --- Device ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# --- Dataset ---
full_dataset = TapeDataset(
    image_dir=r"C:\Users\alisa\Desktop\line_labels\Dataset_sum4\images",
    mask_dir=r"C:\Users\alisa\Desktop\line_labels\Dataset_sum4\masks",
    img_size=256,
    augment=False
)
train_size = int(0.8 * len(full_dataset))
val_size = len(full_dataset) - train_size
train_indices, val_indices = random_split(
    range(len(full_dataset)), [train_size, val_size]
)
train_dataset = TapeDataset(
    image_dir=r"C:\Users\alisa\Desktop\line_labels\Dataset_sum4\images",
    mask_dir=r"C:\Users\alisa\Desktop\line_labels\Dataset_sum4\masks",
    img_size=256,
    augment=True   #  augmentation ON
)

val_dataset = TapeDataset(
    image_dir=r"C:\Users\alisa\Desktop\line_labels\Dataset_sum4\images",
    mask_dir=r"C:\Users\alisa\Desktop\line_labels\Dataset_sum4\masks",
    img_size=256,
    augment=False  #  no augmentation
)

train_dataset = torch.utils.data.Subset(train_dataset, train_indices.indices)
val_dataset = torch.utils.data.Subset(val_dataset, val_indices.indices)
train_loader = DataLoader(train_dataset, batch_size=6, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=6)

# --- Model ---
model = UNet(in_channels=3, out_channels=2).to(device)

# --- Loss & Optimizer ---
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# --- Training Loop ---
epochs = 40
best_val_loss = float("inf")
for epoch in range(epochs):
    model.train()
    total_loss = 0

    for images, masks in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
        images = images.to(device)
        masks = masks.to(device)

        outputs = model(images)
        loss = criterion(outputs, masks)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    print(f"Epoch [{epoch+1}/{epochs}], Training Loss: {avg_loss:.4f}")

    # Optional: Validation loop
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for images, masks in val_loader:
            images = images.to(device)
            masks = masks.to(device)
            outputs = model(images)
            val_loss += criterion(outputs, masks).item()

    val_loss /= len(val_loader)
    print(f"Epoch [{epoch + 1}/{epochs}], Validation Loss: {val_loss:.4f}")

    # Save best model
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), "best_unet_model.pth")
        print("Saved new best model")

# --- Save model ---
torch.save(model.state_dict(), "unet_model6.pth")
print("Model saved as unet_model6.pth")
