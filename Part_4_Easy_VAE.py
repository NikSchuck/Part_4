import torch
from torch.utils.data import Dataset, DataLoader
import glob
import nibabel as nib
import numpy as np
from torchvision import datasets, transforms
import torch.nn as nn
import torch.nn.functional as F

# Device Config
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using", device)

# Custom dataset for OASIS MRI images
class MRIDataset(Dataset):
    def __init__(self, root_dir):
        self.files = sorted(glob.glob(root_dir + "/*.nii"))
    def __len__(self):
        return len(self.files)
    def __getitem__(self, idx):
        img = nib.load(self.files[idx]).get_fdata()
        img = img[..., img.shape[-1]//2]
        img = (img - img.min()) / (img.max() - img.min())
        img = torch.tensor(img, dtype=torch.float32).unsqueeze(0)  # shape (1, H, W)
        return img

# dataset
dataset = MRIDataset("/home/groups/comp3710/oasis_preprocessed")
loader = DataLoader(dataset, batch_size=16, shuffle=True, num_workers=4, pin_memory=True)

# transform
transform = transforms.ToTensor()
dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
loader = DataLoader(dataset, batch_size=128, shuffle=True)

H, W = 64, 64
latent_dim = 16

class VAE(nn.Module):
    def __init__(self):
        super().__init__()
        # Encoder
        self.enc_conv1 = nn.Conv2d(1, 32, 4, stride=2, padding=1)   # H/2
        self.enc_conv2 = nn.Conv2d(32, 64, 4, stride=2, padding=1)  # H/4
        self.enc_conv3 = nn.Conv2d(64, 128, 4, stride=2, padding=1) # H/8

        flat_dim = 128 * (H//8) * (W//8)
        self.fc_mu = nn.Linear(flat_dim, latent_dim)
        self.fc_logvar = nn.Linear(flat_dim, latent_dim)

        # Decoder
        self.fc_dec = nn.Linear(latent_dim, flat_dim)
        self.dec_conv1 = nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1)
        self.dec_conv2 = nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1)
        self.dec_conv3 = nn.ConvTranspose2d(32, 1, 4, stride=2, padding=1)

    def encode(self, x):
        x = F.relu(self.enc_conv1(x))
        x = F.relu(self.enc_conv2(x))
        x = F.relu(self.enc_conv3(x))
        x = x.view(x.size(0), -1)
        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5*logvar)
        eps = torch.randn_like(std)
        return mu + eps*std

    def decode(self, z):
        x = F.relu(self.fc_dec(z))
        x = x.view(x.size(0), 128, H//8, W//8)
        x = F.relu(self.dec_conv1(x))
        x = F.relu(self.dec_conv2(x))
        x = torch.sigmoid(self.dec_conv3(x))
        return x

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon_x = self.decode(z)
        return recon_x, mu, logvar

model = VAE().to(device)

def vae_loss(recon_x, x, mu, logvar):
    recon = F.binary_cross_entropy(recon_x, x, reduction='sum')
    kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return (recon + kld) / x.size(0)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

epochs = 20

for epoch in range(1, epochs + 1):
    model.train()
    train_loss = 0
    for imgs in loader:
        imgs = imgs.to(device)
        optimizer.zero_grad()
        recon, mu, logvar = model(imgs)
        loss = vae_loss(recon, imgs, mu, logvar)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()*imgs.size(0)
    print(f"Epoch {epoch} Avg Loss: {train_loss/len(loader.dataset):.4f}")

model.eval()
with torch.no_grad():
    imgs = next(iter(loader)).to(device)
    recon, _, _ = model(imgs)
    recon = recon.cpu()

import matplotlib.pyplot as plt

# Show first 8 original vs reconstructed
for i in range(8):
    plt.subplot(2,8,i+1)
    plt.imshow(imgs[i,0].cpu(), cmap='gray')
    plt.axis('off')
    plt.subplot(2,8,i+9)
    plt.imshow(recon[i,0], cmap='gray')
    plt.axis('off')
plt.suptitle("Original (top) vs Reconstructed (bottom)")
plt.show()
