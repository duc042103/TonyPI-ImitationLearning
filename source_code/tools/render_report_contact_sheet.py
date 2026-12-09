from pathlib import Path
from PIL import Image, ImageDraw

files = sorted(Path("tmp/report_render").glob("page-*.png"))
tiles = []
for i, path in enumerate(files, 1):
    image = Image.open(path).convert("RGB")
    image.thumbnail((320, 450))
    tile = Image.new("RGB", (340, 485), "white")
    tile.paste(image, ((340-image.width)//2, 10))
    ImageDraw.Draw(tile).text((12, 462), f"Page {i}", fill="black")
    tiles.append(tile)
sheet = Image.new("RGB", (1020, ((len(tiles)+2)//3)*485), "#d6dfe5")
for i, tile in enumerate(tiles):
    sheet.paste(tile, ((i % 3)*340, (i//3)*485))
sheet.save("tmp/report_render/contact.png")
