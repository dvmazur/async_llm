"""Picklable image work for the live planner, independent of ROS and motors."""

import base64
import io
from . import timing

from .map_memory import accumulated_view
from .render import render_map


def encode_png(image, destination):
    buffer = io.BytesIO()
    with timing.span(f'{destination.stem}.encode_png'):
        image.save(buffer, format='PNG', compress_level=1)
    data = buffer.getvalue()
    with timing.span(f'{destination.stem}.write_png'):
        destination.write_bytes(data)
    with timing.span(f'{destination.stem}.base64'):
        return base64.b64encode(data).decode()


def snapshot_images(camera, grid, pose, candidates, path, active, objects, folder, camera_png=None):
    with timing.span('local_map.render'):
        image, _ = render_map(grid, pose, candidates, path, active, objects)
    camera_file = folder / 'camera.png'
    if camera_png is None:
        camera_png = encode_png(camera, camera_file)
    else:
        with timing.span('camera.reuse_png'):
            camera_file.write_bytes(base64.b64decode(camera_png))
    return camera_png, encode_png(image, folder / 'map.png')


def accumulated_image(grid, pose, trail, local, now, folder):
    with timing.span('accumulated_map.render'):
        image, metadata = accumulated_view(grid, pose, trail, local, now, stable=True)
    if image is None:
        return None, metadata
    return encode_png(image, folder / 'accumulated_map.png'), metadata


def record_images(camera, grid, pose, candidates, trail, active, camera_file, map_file):
    camera.save(camera_file, quality=85)
    image, projection = render_map(grid, pose, candidates, trail, active)
    image.save(map_file)
    return projection
