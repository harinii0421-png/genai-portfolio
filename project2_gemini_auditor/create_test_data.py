from PIL import Image, ImageDraw

# 1. Valid Bottle: Navy Blue Water Bottle on pure white background
img1 = Image.new("RGB", (500, 500), color=(255, 255, 255))
d1 = ImageDraw.Draw(img1)
d1.rectangle([215, 70, 285, 110], fill=(180, 185, 190), outline=(100, 100, 100), width=2)
d1.rounded_rectangle([185, 110, 315, 420], radius=25, fill=(25, 55, 109), outline=(15, 35, 70), width=3)
img1.save("sample_data/1_valid_bottle.png")

# 2. Violation Charger: White 2-Port Charger + Red Promotional Overlay
img2 = Image.new("RGB", (500, 500), color=(245, 245, 245))
d2 = ImageDraw.Draw(img2)
d2.rounded_rectangle([150, 120, 350, 360], radius=20, fill=(255, 255, 255), outline=(160, 160, 160), width=3)
d2.rectangle([205, 180, 295, 205], fill=(40, 40, 40))
d2.rectangle([205, 240, 295, 265], fill=(40, 40, 40))
d2.rectangle([40, 40, 260, 95], fill=(220, 38, 38))
d2.text((55, 60), "50% OFF! SALE!", fill=(255, 255, 255))
img2.save("sample_data/2_violation_charger.png")

# 3. Mismatch Notebook: Single Red Notebook (will test against "Pack of 3 Black Notebooks")
img3 = Image.new("RGB", (500, 500), color=(255, 255, 255))
d3 = ImageDraw.Draw(img3)
d3.rounded_rectangle([160, 90, 340, 410], radius=12, fill=(200, 35, 45), outline=(130, 20, 25), width=3)
d3.rectangle([160, 90, 185, 410], fill=(140, 20, 30))  # Notebook spine
img3.save("sample_data/3_mismatch_notebook.png")

# 4. Sparse-Text Mouse: Clean Grey 2-Button Wireless Mouse (for attribute extraction test)
img4 = Image.new("RGB", (500, 500), color=(255, 255, 255))
d4 = ImageDraw.Draw(img4)
d4.ellipse([175, 110, 325, 390], fill=(120, 125, 130), outline=(70, 75, 80), width=3)
d4.line([250, 110, 250, 220], fill=(60, 60, 60), width=3)  # Left/Right button divider
d4.rectangle([242, 145, 258, 190], fill=(40, 40, 40))      # Scroll wheel
img4.save("sample_data/4_sparse_mouse.png")

# 5. Clean Watch Photo (will test against banned text claims like "100% Waterproof #1 Best")
img5 = Image.new("RGB", (500, 500), color=(255, 255, 255))
d5 = ImageDraw.Draw(img5)
d5.rectangle([225, 60, 275, 440], fill=(50, 50, 55))       # Watch strap
d5.ellipse([175, 175, 325, 325], fill=(30, 35, 40), outline=(190, 160, 90), width=6)  # Watch dial
img5.save("sample_data/5_watch_text_violation.png")

print("Successfully created all 5 test images inside sample_data/!")
