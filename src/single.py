import random
from PIL import Image, ImageDraw

def generate_image(
    objects: dict[str, tuple[int, int, int]],
    background: str | tuple[int, int, int],
    size: tuple[int, int],
    resolution: int
):
    """
    Generate an image with geometric shapes on a specified background.
    
    Args:
        objects (dict): Dictionary where keys are shape types ('square', 'triangle', 'circle', etc.)
                       and values are colors for those shapes
        background (str or tuple): Background color as string ('white', 'black') or RGB tuple (255, 255, 255)
                                  Use 'random' for random colored background
        size (tuple): Image dimensions as (width, height) in pixels
        resolution (int): DPI resolution for the image
    
    Returns:
        PIL.Image: Generated image with the specified shapes and background
    """
    width, height = size
    
    # Create image with specified background
    if background == 'random':
        bg_color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
    else:
        bg_color = background
    
    # Create image
    img = Image.new('RGB', (width, height), bg_color)
    draw = ImageDraw.Draw(img)
    
    # Draw shapes
    for shape_type, color in objects.items():
        # Generate random position and size for each shape
        shape_size = min(width, height) // 6  # Base size relative to image
        x = random.randint(shape_size, width - shape_size)
        y = random.randint(shape_size, height - shape_size)
        
        if shape_type.lower() == 'square':
            # Draw square
            draw.rectangle([x - shape_size//2, y - shape_size//2, 
                           x + shape_size//2, y + shape_size//2], fill=color)
        
        elif shape_type.lower() == 'circle':
            # Draw circle
            draw.ellipse([x - shape_size//2, y - shape_size//2,
                         x + shape_size//2, y + shape_size//2], fill=color)
        
        elif shape_type.lower() == 'triangle':
            # Draw triangle
            points = [(x, y - shape_size//2),  # Top point
                     (x - shape_size//2, y + shape_size//2),  # Bottom left
                     (x + shape_size//2, y + shape_size//2)]  # Bottom right
            draw.polygon(points, fill=color)
        
        elif shape_type.lower() == 'rectangle':
            # Draw rectangle (wider than square)
            rect_width = shape_size * 1.5
            rect_height = shape_size
            draw.rectangle([x - rect_width//2, y - rect_height//2,
                           x + rect_width//2, y + rect_height//2], fill=color)
    
    # Set DPI resolution
    img.info['dpi'] = (resolution, resolution)
    
    return img

if __name__ == "__main__":
   
   generate_image(
    objects={
        'square': (255, 0, 0),
        'circle': (0, 255, 0),
        'triangle': (0, 0, 255),
        'rectangle': (255, 255, 0)
    },
    background='random',
    size=(100, 100),
    resolution=72
   ).save('image.png')