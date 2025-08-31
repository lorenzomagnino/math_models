# Interactive Mobius Strip Visualization

![Mobius Strip Animation Cover](mobius_animation.gif)

This project creates a 3D visualization of a Mobius strip with an animated moving point that draws a continuous trail, styled to resemble a holographic display. It uses JAX for numerical computation and PyVista for 3D visualization and animation.

## Features

- **3D Mobius Strip**: Wireframe visualization with custom blue-purple color (#6294F5)
- **Animated Moving Point**: Cyan sphere that travels along the center line
- **Growing Trail**: Cyan trail that extends as the point moves
- **Rotating Camera**: Camera rotates around the scene for better 3D perspective
- **Multiple Loops**: Animation runs for 4 complete loops at 20 FPS
- **GIF Export**: Creates animated GIF showing the complete animation

## Requirements

- Python 3.8 or newer
- Dependencies: JAX, PyVista, PyQt5, imageio, PyYAML

## Installation

### Using uv (recommended)
```bash
uv venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
uv pip install -r requirements.txt
```

### Using pip
```bash
pip install jax jaxlib pyvista pyqt5 imageio pyyaml
```

## How to Run

1. Run the script:
```bash
python mobius_animation.py
```

2. Choose your option:
   - Option 1: Simple static visualization
   - Option 2: Create animated GIF with moving point and trail

## Result

After choosing option 2:
- Generates 240 frames (4 loops × 60 frames per loop)
- Creates `mobius_animation.gif` with the moving point and trail
- Camera rotates around the scene for 3D perspective

## Project Structure

```
math_models/
├── README.md
├── mobius_animation.py
├── config.yaml
├── requirements.txt
├── pyproject.toml
└── mobius_animation.gif (generated)
```

## Configuration

All animation parameters can be customized in `config.yaml`:
- Colors, speeds, dimensions
- Animation loops and frame rates
- Camera settings and rendering options

## Mathematical Foundation

The Mobius strip uses parametric equations:
- **x** = (R + v·cos(u/2))·cos(u)
- **y** = (R + v·cos(u/2))·sin(u)  
- **z** = v·sin(u/2)

Where R = 2.0 (radius), w = 0.5 (half-width), u ∈ [0, 2π], v ∈ [-w, w]

## License

MIT License
