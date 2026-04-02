import os
import subprocess
import tempfile
import textwrap
from pathlib import Path
from typing import List, Optional
import shutil
from dotenv import load_dotenv

load_dotenv()


def _default_blender_path() -> str:
    """Return a plausible default location for Blender on Windows.

    The user can override by setting the BLENDER_PATH environment variable or
    by explicitly passing `blender_path` to any public function in this module.
    """
    env_path = os.getenv("BLENDER_PATH")
    if env_path and Path(env_path).is_file():
        return env_path

    from_path = shutil.which("blender")
    if from_path and Path(from_path).is_file():
        return from_path

    base_dir = Path(r"C:\Program Files\Blender Foundation")
    dynamic_candidates: List[str] = []
    if base_dir.is_dir():
        dynamic_candidates.extend(
            str(p / "blender.exe") for p in base_dir.glob("Blender*")
        )

    candidates = [
        r"C:\\Program Files\\Blender Foundation\\Blender 4.4\\blender.exe",
        r"C:\\Program Files\\Blender Foundation\\Blender 4.0\\blender.exe",
        r"C:\\Program Files\\Blender Foundation\\Blender 3.6\\blender.exe",
    ] + dynamic_candidates
    for c in candidates:
        if Path(c).is_file():
            return c

    raise FileNotFoundError(
        "Blender executable not found. Please install Blender or set the "
        "BLENDER_PATH environment variable to point to the blender.exe file."
    )


def _create_blender_script(
    python_code: str,
    output_dir: str,
    file_prefix: str,
    num_views: int = 6,
    image_size: int = 1024,
) -> str:
    script = f"""
import bpy
import math
import mathutils
import os

OUTPUT_DIR = r"{output_dir}"
NUM_VIEWS = {num_views}
FILE_PREFIX = r"{file_prefix}"
IMAGE_SIZE = {image_size}

bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete()

{python_code}

glb_path = os.path.join(OUTPUT_DIR, f"{{FILE_PREFIX}}.glb")
bpy.ops.export_scene.gltf(filepath=glb_path, export_format='GLB')

min_x = min_y = min_z =  1e18
max_x = max_y = max_z = -1e18
depsgraph = bpy.context.evaluated_depsgraph_get()

for obj in bpy.context.scene.objects:
    if obj.type != 'MESH':
        continue
    eval_obj = obj.evaluated_get(depsgraph)
    mesh = eval_obj.to_mesh()
    for v in mesh.vertices:
        world_v = eval_obj.matrix_world @ v.co
        min_x = min(min_x, world_v.x)
        min_y = min(min_y, world_v.y)
        min_z = min(min_z, world_v.z)
        max_x = max(max_x, world_v.x)
        max_y = max(max_y, world_v.y)
        max_z = max(max_z, world_v.z)
    eval_obj.to_mesh_clear()

center = mathutils.Vector(((min_x + max_x) / 2.0,
                           (min_y + max_y) / 2.0,
                           (min_z + max_z) / 2.0))

size_x = max_x - min_x
size_y = max_y - min_y
size_z = max_z - min_z
radius = (size_x**2 + size_y**2 + size_z**2) ** 0.5 / 2.0

cam_dist = radius * 3.0

pivot = bpy.data.objects.new("RenderPivot", None)
pivot.location = center
bpy.context.scene.collection.objects.link(pivot)

scene = bpy.context.scene
scene.render.film_transparent = True
scene.render.image_settings.file_format = 'PNG'
scene.render.resolution_x = IMAGE_SIZE
scene.render.resolution_y = IMAGE_SIZE
scene.render.resolution_percentage = 100

bpy.context.scene.render.engine = 'CYCLES'
bpy.context.scene.cycles.samples = 64

try:
    prefs = bpy.context.preferences
    cprefs = prefs.addons['cycles'].preferences
    cprefs.get_devices()
    for d in cprefs.devices:
        d.use = d.type != 'CPU'
    bpy.context.scene.cycles.device = 'GPU' if any(d.use and d.type != 'CPU' for d in cprefs.devices) else 'CPU'
except Exception:
    bpy.context.scene.cycles.device = 'CPU'

def _setup_camera(location):
    cam_data = bpy.data.cameras.new('Camera')
    cam_obj = bpy.data.objects.new('Camera', cam_data)
    bpy.context.scene.collection.objects.link(cam_obj)
    bpy.context.scene.camera = cam_obj
    cam_obj.location = location

    constraint = cam_obj.constraints.new(type='TRACK_TO')
    constraint.target = pivot
    constraint.track_axis = 'TRACK_NEGATIVE_Z'
    constraint.up_axis = 'UP_Y'

    cam_data.lens = 35
    cam_data.clip_start = radius / 100.0
    cam_data.clip_end = radius * 50.0
    return cam_obj

world = bpy.context.scene.world
if world.use_nodes:
    bg_node = world.node_tree.nodes.get("Background")
    if bg_node:
        bg_node.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        bg_node.inputs["Strength"].default_value = 0.8
else:
    world.use_nodes = True
    bg_node = world.node_tree.nodes.get("Background")
    if bg_node:
        bg_node.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        bg_node.inputs["Strength"].default_value = 0.8

bpy.ops.object.select_by_type(type='LIGHT')
bpy.ops.object.delete(use_global=False)

key_light_data = bpy.data.lights.new(name='KeyLight', type='AREA')
key_light_data.energy = 200
key_light_data.size = radius * 2.0
key_light_obj = bpy.data.objects.new('KeyLight', key_light_data)
bpy.context.collection.objects.link(key_light_obj)
key_light_obj.location = (0, -cam_dist * 0.5, cam_dist * 1.2)
key_light_obj.rotation_euler = (math.radians(30), 0, 0)

for i in range(NUM_VIEWS):
    if i < NUM_VIEWS - 2:
        angle_rad = math.radians(i * 360.0 / (NUM_VIEWS - 2))
        cam_x = center.x + cam_dist * math.cos(angle_rad)
        cam_y = center.y + cam_dist * math.sin(angle_rad)
        cam_z = center.z + radius
        cam_loc = (cam_x, cam_y, cam_z)
    elif i == NUM_VIEWS - 2:
        cam_loc = (center.x, center.y, center.z + cam_dist)
    else:
        cam_loc = (center.x, center.y, center.z - cam_dist)

    cam_obj = _setup_camera(cam_loc)

    scene.render.filepath = os.path.join(OUTPUT_DIR, f"{{FILE_PREFIX}}_{{i+1}}.png")
    bpy.ops.render.render(write_still=True)

    bpy.data.objects.remove(cam_obj, do_unlink=True)
"""
    return textwrap.dedent(script)


def render_python_file(
    python_file_path: str,
    blender_path: Optional[str] = None,
    num_views: int = 6,
    image_size: int = 1024,
) -> List[str]:
    blender_exec = blender_path or _default_blender_path()
    python_file_path = os.path.abspath(python_file_path)
    if not os.path.isfile(python_file_path):
        raise FileNotFoundError(f"Python file not found: {python_file_path}")

    with open(python_file_path, 'r', encoding='utf-8') as f:
        python_code = f.read()

    output_dir = os.path.dirname(python_file_path)
    file_prefix = Path(python_file_path).stem

    script_content = _create_blender_script(
        python_code=python_code,
        output_dir=output_dir,
        file_prefix=file_prefix,
        num_views=num_views,
        image_size=image_size,
    )

    with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".py") as temp_script:
        temp_script.write(script_content)
        temp_script_path = temp_script.name

    try:
        cmd = [
            blender_exec,
            "--background",
            "--factory-startup",
            "--python",
            temp_script_path,
        ]
        subprocess.run(cmd, check=True)
    finally:
        try:
            os.remove(temp_script_path)
        except OSError:
            pass

    image_paths = [
        os.path.join(output_dir, f"{file_prefix}_{i+1}.png") for i in range(num_views)
    ]
    glb_path = os.path.join(output_dir, f"{file_prefix}.glb")
    return image_paths + [glb_path]


def render_python_directory(
    directory: str = "llm",
    blender_path: Optional[str] = None,
    num_views: int = 6,
    image_size: int = 512,
    recursive: bool = True,
) -> List[str]:
    pattern = "**/*.py" if recursive else "*.py"
    all_files: List[str] = []
    for python_file in Path(directory).glob(pattern):
        print(f"Processing: {python_file}")
        try:
            files_created = render_python_file(
                str(python_file),
                blender_path=blender_path,
                num_views=num_views,
                image_size=image_size,
            )
            all_files.extend(files_created)
            print(f"Created {len(files_created)} files for {python_file}")
        except Exception as e:
            print(f"Error processing {python_file}: {e}")
    return all_files


if __name__ == "__main__":
    files_created = render_python_directory(directory="gemini-2.5-pro")
    print(f"Total files created: {len(files_created)}")
