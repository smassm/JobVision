import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np
from djitellopy import tello
import time

# --- Device ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# --- U-Net Definition ---
class UNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=2, features = [32, 64, 128, 256]):
        super(UNet, self).__init__()
        self.downs = nn.ModuleList()
        self.ups = nn.ModuleList()

        # Encoder
        for feature in features:
            self.downs.append(self.conv_block(in_channels, feature))
            in_channels = feature
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Bottleneck
        self.bottleneck = self.conv_block(features[-1], features[-1]*2)

        # Decoder
        for feature in reversed(features):
            self.ups.append(nn.ConvTranspose2d(feature*2, feature, kernel_size=2, stride=2))
            self.ups.append(self.conv_block(feature*2, feature))

        # Final layer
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

        for down in self.downs:
            x = down(x)
            skip_connections.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)
        skip_connections = skip_connections[::-1]

        for idx in range(0, len(self.ups), 2):
            x = self.ups[idx](x)
            skip_connection = skip_connections[idx//2]

            if x.shape != skip_connection.shape:
                x = F.interpolate(x, size=skip_connection.shape[2:])

            x = torch.cat((skip_connection, x), dim=1)
            x = self.ups[idx+1](x)

        return self.final_conv(x)

# --- Connect to Tello ---
tello = tello.Tello()
tello.connect()
print("battery:", tello.get_battery())
tello.streamon()
time.sleep(5)

# --- Load model ---
model = UNet().to(device)
model.load_state_dict(torch.load("best_unet_model.pth", map_location=device))
model.eval()

fin_size = 640
img_size = 256
kernel = np.ones((5,5), np.uint8)

# --- Main loop ---
while True:
    image = tello.get_frame_read().frame
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Resize to match training size
    image_resized = cv2.resize(image_rgb, (img_size, img_size))
    image_tensor = torch.tensor(image_resized).permute(2, 0, 1).float() / 255.0
    image_tensor = image_tensor.unsqueeze(0).to(device)  # add batch dimension

    # --- Inference ---
    with torch.no_grad():
        output = model(image_tensor)  # shape [1, 2, H, W]
        probs = torch.softmax(output, dim=1)
        tape_prob = probs[0, 1]
        pred_mask = (tape_prob > 0.7).float()
        pred_mask = pred_mask.cpu().numpy().astype(np.uint8)

    # --- Resize mask to original size ---
    mask_resized = cv2.resize(pred_mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
    mask_uint8 = (mask_resized * 255).astype(np.uint8)

    # --- Connected components to keep largest region ---
    binary_mask = (mask_resized == 1).astype(np.uint8)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
    best_score = 0
    mask_cleaned = np.zeros_like(binary_mask)
    tape_prob_resized = cv2.resize(tape_prob.cpu().numpy(), (image.shape[1], image.shape[0]),interpolation=cv2.INTER_LINEAR)

    # Loop over all components (skip background label 0)
    for label in range(1, num_labels):
        component_mask = (labels == label)
        # Sum the probabilities of the component
        score = tape_prob_resized[component_mask].sum()

        if score > best_score:
            best_score = score
            mask_cleaned = component_mask.astype(np.uint8)

    # Morphological closing
    mask_cleaned = cv2.morphologyEx(mask_cleaned, cv2.MORPH_CLOSE, kernel)
    # --- Overlay mask in red ---
    overlay = image.copy()
    overlay[mask_cleaned == 1] = [0, 0, 255]  # red in BGR
    overlay = cv2.resize(overlay, (640, 640))
    cv2.imshow("Tape Overlay", overlay)
    clean_mask_show = cv2.resize((mask_cleaned * 255).astype(np.uint8), (640, 640))
    cv2.imshow("Mask", clean_mask_show)
    cv2.imshow("Original", cv2.resize(image, (640, 640)))

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break

cv2.destroyAllWindows()
