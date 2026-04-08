import pygame
import os

pygame.init()

input_path = 'pixilart-sprite.png'
output_folder = 'assets/heart'
tile_size = 32

if not os.path.exists(output_folder):
    os.makedirs(output_folder)

sheet = pygame.image.load(input_path)
sheet_w, sheet_h = sheet.get_size()

rows = sheet_h // tile_size
cols = sheet_w // tile_size

for r in range(rows):
    for c in range(cols):
        rect = pygame.Rect(c * tile_size, r * tile_size, tile_size, tile_size)
        sprite = pygame.Surface((tile_size, tile_size), pygame.SRCALPHA)
        sprite.blit(sheet, (0, 0), rect)

        filename = f"sprite_{r}_{c}.png"
        pygame.image.save(sprite, os.path.join(output_folder, filename))

pygame.quit()