"""
Interactive Mobius Strip Visualization with Animated Moving Point

This module creates a 3D visualization of a Mobius strip with an animated point
that draws a continuous trail, styled to resemble a holographic display.
Features include rotating camera view, multiple animation loops, and GIF export.
"""

import jax.numpy as jnp
from jax import jit
import pyvista as pv
import numpy as np
import imageio
import yaml
from pathlib import Path


def load_config():
    """Load configuration from YAML file."""
    config_path = Path(__file__).parent / "config.yaml"
    with open(config_path, "r") as file:
        return yaml.safe_load(file)


@jit
def get_mobius_point(u, R, w):
    """Generates a single 3D point on the Mobius strip at parameter u."""
    x = R * jnp.cos(u)
    y = R * np.sin(u)
    z = 0.0
    return x, y, z


def create_mobius_strip_mesh(config):
    """Creates the base Mobius strip mesh using JAX for efficient computation."""
    u_values = jnp.linspace(0, 2 * jnp.pi, config["mobius"]["resolution_u"])
    v_values = jnp.linspace(
        -config["mobius"]["width"],
        config["mobius"]["width"],
        config["mobius"]["resolution_v"],
    )
    u_grid, v_grid = jnp.meshgrid(u_values, v_values)

    x_coords = (config["mobius"]["radius"] + v_grid * jnp.cos(u_grid / 2)) * jnp.cos(
        u_grid
    )
    y_coords = (config["mobius"]["radius"] + v_grid * jnp.cos(u_grid / 2)) * jnp.sin(
        u_grid
    )
    z_coords = v_grid * jnp.sin(u_grid / 2)

    x_coords = np.asarray(x_coords)
    y_coords = np.asarray(y_coords)
    z_coords = np.asarray(z_coords)

    return pv.StructuredGrid(x_coords, y_coords, z_coords)


def create_center_line_points(config):
    """Creates the center line points for the moving point animation."""
    center_u = np.linspace(0, 2 * jnp.pi, config["animation"]["frames_per_loop"])
    center_x = config["mobius"]["radius"] * np.cos(center_u)
    center_y = config["mobius"]["radius"] * np.sin(center_u)
    center_z = np.zeros_like(center_u)

    return center_x, center_y, center_z


def create_mobius_gif(config):
    """Creates an animated GIF of the Mobius strip with a moving point and trail."""
    print("Creating animated GIF of Mobius strip with moving point...")

    base_mesh = create_mobius_strip_mesh(config)
    center_x, center_y, center_z = create_center_line_points(config)

    print(
        f"Generating animation frames for {config['animation']['total_loops']} loops..."
    )

    total_frames = (
        config["animation"]["frames_per_loop"] * config["animation"]["total_loops"]
    )
    frames = []

    for frame in range(total_frames):
        loop_number = frame // config["animation"]["frames_per_loop"]
        position_in_loop = frame % config["animation"]["frames_per_loop"]

        plotter = pv.Plotter(
            window_size=[
                config["rendering"]["window_width"],
                config["rendering"]["window_height"],
            ],
            off_screen=True,
        )
        plotter.background_color = config["visual"]["background_color"]

        plotter.add_mesh(
            base_mesh,
            style="wireframe",
            line_width=config["rendering"]["line_width"],
            color=config["visual"]["strip_color"],
            show_edges=True,
            edge_color=config["visual"]["strip_color"],
            opacity=config["visual"]["strip_opacity"],
        )

        trail_points = []
        for i in range(frame + 1):
            pos_idx = i % config["animation"]["frames_per_loop"]
            trail_points.append(
                [center_x[pos_idx], center_y[pos_idx], center_z[pos_idx]]
            )

        if len(trail_points) > config["animation"]["trail_max_length"]:
            trail_points = trail_points[-config["animation"]["trail_max_length"] :]

        if len(trail_points) >= 2:
            trail_array = np.array(trail_points)
            trail_line = pv.lines_from_points(trail_array)
            plotter.add_mesh(
                trail_line,
                render_lines_as_tubes=True,
                line_width=config["rendering"]["trail_line_width"],
                color=config["visual"]["trail_color"],
                opacity=config["visual"]["trail_opacity"],
            )

        current_x = center_x[position_in_loop]
        current_y = center_y[position_in_loop]
        current_z = center_z[position_in_loop]

        moving_point = pv.Sphere(
            radius=config["rendering"]["point_radius"],
            center=(current_x, current_y, current_z),
        )
        plotter.add_mesh(
            moving_point,
            color=config["visual"]["point_color"],
            render_points_as_spheres=True,
            point_size=config["rendering"]["point_size"],
        )

        rotation_angle = (frame / total_frames) * 2 * np.pi
        camera_x = config["camera"]["distance"] * np.cos(rotation_angle)
        camera_y = config["camera"]["distance"] * np.sin(rotation_angle)
        camera_z = config["camera"]["height"]

        plotter.camera_position = [camera_x, camera_y, camera_z]
        plotter.camera.focal_point = [0, 0, 0]
        plotter.camera.zoom(config["camera"]["zoom"])

        frame_image = plotter.screenshot()
        frames.append(frame_image)
        plotter.close()

        if (frame + 1) % config["animation"]["frames_per_loop"] == 0:
            print(
                f"Completed loop {loop_number + 1}/{config['animation']['total_loops']} (frame {frame + 1}/{total_frames})"
            )

    print("All frames generated! Creating GIF...")

    gif_filename = "mobius_animation.gif"
    imageio.mimsave(
        gif_filename, frames, duration=config["animation"]["frame_duration"]
    )

    print(f"GIF created successfully: {gif_filename}")
    print(
        f"You can now view the animated GIF showing {config['animation']['total_loops']} loops with rotating view!"
    )


def create_simple_visualization(config):
    """Creates a simple static visualization of the Mobius strip."""
    print("Creating simple Mobius strip visualization...")

    base_mesh = create_mobius_strip_mesh(config)

    plotter = pv.Plotter(
        window_size=[
            config["rendering"]["simple_window_width"],
            config["rendering"]["simple_window_height"],
        ]
    )
    plotter.background_color = config["visual"]["background_color"]

    plotter.add_mesh(
        base_mesh,
        style="wireframe",
        line_width=config["rendering"]["line_width"],
        color=config["visual"]["strip_color"],
        show_edges=True,
        edge_color=config["visual"]["strip_color"],
    )

    plotter.camera_position = [3, 2, 2]
    plotter.camera.zoom(config["camera"]["zoom"])

    print("Mobius strip visualization created!")
    print("Use your mouse to rotate, zoom, and pan the visualization.")

    plotter.show()


def main():
    """Main function that provides a menu for choosing visualization options."""
    try:
        config = load_config()
        print("Configuration loaded successfully!")
    except Exception as e:
        print(f"Error loading configuration: {e}")
        print("Using default configuration...")
        config = {
            "mobius": {
                "radius": 2.0,
                "width": 0.5,
                "resolution_u": 200,
                "resolution_v": 50,
            },
            "animation": {
                "frames_per_loop": 60,
                "total_loops": 4,
                "trail_max_length": 200,
                "frame_duration": 0.05,
            },
            "camera": {"distance": 3.5, "height": 2.0, "zoom": 1.2},
            "visual": {
                "strip_color": "#6294F5",
                "point_color": "cyan",
                "trail_color": "cyan",
                "strip_opacity": 0.5,
                "trail_opacity": 0.8,
                "background_color": "black",
            },
            "rendering": {
                "window_width": 800,
                "window_height": 600,
                "simple_window_width": 1024,
                "simple_window_height": 768,
                "point_size": 15,
                "point_radius": 0.08,
                "line_width": 1,
                "trail_line_width": 4,
            },
        }

    print("Choose visualization type:")
    print("1. Simple visualization")
    print("2. Create animated GIF (moving point with trail)")

    choice = input("Enter your choice (1 or 2): ").strip()

    if choice == "2":
        create_mobius_gif(config)
    else:
        create_simple_visualization(config)


if __name__ == "__main__":
    main()
