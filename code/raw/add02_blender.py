"""Blender (4.5, headless) render of a coloured triangle mesh: used for the sphere patterns (item 2) and
the folded sheets (item 16).  Run inside Blender:

    blender -b --python add02_blender.py -- IN.npz OUT.png [--res 900] [--samples 48] [--az 30] [--el 25]
                                              [--ortho 1] [--zoom 1.0] [--engine CYCLES|WORKBENCH]

IN.npz holds  V (n x 3 vertex positions), T (m x 3 triangles), RGB (n x 3 vertex colours in 0..1).
The background is transparent, so matplotlib can place the PNG on the book's white page.
"""
import sys
import math
import numpy as np
import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
src, out = argv[0], argv[1]
opt = dict(res=900, samples=48, az=30.0, el=25.0, ortho=1.0, zoom=1.0, engine="CYCLES", aspect=1.0)
for i in range(2, len(argv), 2):
    k = argv[i].lstrip("-")
    opt[k] = type(opt[k])(argv[i + 1]) if not isinstance(opt[k], str) else argv[i + 1]

d = np.load(src)
V, T, RGB = d["V"].astype(float), d["T"].astype(int), d["RGB"].astype(float)
ctr = 0.5 * (V.min(0) + V.max(0))
V = V - ctr

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene

me = bpy.data.meshes.new("field")
me.from_pydata([tuple(v) for v in V], [], [tuple(t) for t in T])
me.update()
for p in me.polygons:
    p.use_smooth = True
col = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
rgba = np.column_stack([RGB, np.ones(len(RGB))]).ravel()
col.data.foreach_set("color", rgba)
obj = bpy.data.objects.new("field", me)
scene.collection.objects.link(obj)

mat = bpy.data.materials.new("m")
mat.use_nodes = True
nt = mat.node_tree
bsdf = nt.nodes["Principled BSDF"]
attr = nt.nodes.new("ShaderNodeAttribute")
attr.attribute_name = "Col"
nt.links.new(attr.outputs["Color"], bsdf.inputs["Base Color"])
bsdf.inputs["Roughness"].default_value = 0.55
obj.data.materials.append(mat)

# camera on a sphere of directions (az, el) looking at the centre
rad = float(np.linalg.norm(V, axis=1).max())
az, el = math.radians(opt["az"]), math.radians(opt["el"])
dirv = Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
cam_d = bpy.data.cameras.new("cam")
if opt["ortho"] > 0:
    cam_d.type = "ORTHO"
    cam_d.ortho_scale = 2.1 * rad / opt["zoom"]
else:
    cam_d.lens = 50
cam = bpy.data.objects.new("cam", cam_d)
cam.location = dirv * rad * 4.0
scene.collection.objects.link(cam)
cam.rotation_euler = (-dirv).to_track_quat("-Z", "Y").to_euler()
scene.camera = cam

# key light from upper left of the camera, plus soft world light
sun = bpy.data.lights.new("sun", "SUN")
sun.energy = 3.0
sun.angle = math.radians(10)
so = bpy.data.objects.new("sun", sun)
ld = Vector((math.cos(el + 0.5) * math.cos(az + 0.6), math.cos(el + 0.5) * math.sin(az + 0.6), math.sin(el + 0.5)))
so.rotation_euler = (-ld).to_track_quat("-Z", "Y").to_euler()
scene.collection.objects.link(so)
world = bpy.data.worlds.new("w")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Color"].default_value = (1, 1, 1, 1)
world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.55
scene.world = world

r = scene.render
r.resolution_x = int(opt["res"])
r.resolution_y = int(opt["res"] / opt["aspect"])
r.film_transparent = True
r.image_settings.file_format = "PNG"
r.image_settings.color_mode = "RGBA"
scene.view_settings.view_transform = "Standard"      # keep the colormap's colours
if opt["engine"] == "CYCLES":
    r.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = int(opt["samples"])
    scene.cycles.use_denoising = True
else:
    r.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "VERTEX"
r.filepath = out
bpy.ops.render.render(write_still=True)
print("rendered", out)
