#!/usr/bin/env python3
"""Quick test to composite separate FG/BG and run harmonization"""
from PIL import Image
import numpy as np
import subprocess

# Load images
fg = Image.open('subject.png').convert('RGB')
bg = Image.open('background.png').convert('RGB')
mask = Image.open('mask.png').convert('L')

# Resize all to same size (512x512 for now)
fg = fg.resize((512, 512))
bg = bg.resize((512, 512))
mask = mask.resize((512, 512))

# Create composite
fg_np = np.array(fg).astype(float)
bg_np = np.array(bg).astype(float)
mask_np = np.array(mask).astype(float) / 255.0

# Simple alpha composite
composite = fg_np * mask_np[:,:,None] + bg_np * (1 - mask_np[:,:,None])
composite = composite.astype(np.uint8)

# Save composite and mask
Image.fromarray(composite).save('composite_test.jpg')
Image.fromarray((mask_np * 255).astype(np.uint8)).save('mask_test.png')

# Run harmonization
print("Running harmonization on composite...")
subprocess.run([
    '/workspace/.venv311/bin/python', 'harmonize_single.py',
    '--input', 'composite_test.jpg',
    '--mask', 'mask_test.png',
    '--output', 'result.png'
])

print("Done! Result saved to result.png")
