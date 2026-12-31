"""Product shots for the adverts, on a clear background. blender -b --factory-startup -P art/shots.py -- [names]"""
import bpy, sys, os, math, time
from mathutils import Vector, Matrix
H = os.path.dirname(os.path.abspath(__file__)); want = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
sc = bpy.context.scene


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True); s = bpy.context.scene; s.render.engine = 'CYCLES'; s.cycles.samples = 24; s.cycles.use_denoising = True
    try:
        p = bpy.context.preferences.addons['cycles'].preferences; p.compute_device_type = 'METAL'; p.get_devices(); [setattr(d, 'use', True) for d in p.devices]; s.cycles.device = 'GPU'
    except Exception as e: print('cpu', e)
    s.render.film_transparent = True; s.render.image_settings.file_format = 'PNG'; s.render.image_settings.color_mode = 'RGBA'; s.view_settings.view_transform = 'AgX'; s.view_settings.look = 'AgX - Medium High Contrast'
    w = bpy.data.worlds.new('w'); s.world = w; w.use_nodes = True; n = w.node_tree; e = n.nodes.new('ShaderNodeTexEnvironment'); e.image = bpy.data.images.load(f'{H}/models/studio.hdr'); n.links.new(e.outputs[0], n.nodes['Background'].inputs[0]); n.nodes['Background'].inputs[1].default_value = 1.0
    return s


def put(name, at=(0, 0, 0), size=1.0, rot=(0, 0, 0), pick=None):
    """A Poly Haven model scaled so its longest side is `size`, standing at `at`"""
    old = set(bpy.data.objects); bpy.ops.import_scene.gltf(filepath=f'{H}/models/{name}/{name}.gltf'); new = [o for o in bpy.data.objects if o not in old]
    ms = [o for o in new if o.type == 'MESH']
    if pick is not None:
        ms.sort(key=lambda o: o.name); keep = ms[pick:pick + 1]; [bpy.data.objects.remove(o) for o in ms if o not in keep]; ms = keep; new = [o for o in bpy.data.objects if o not in old]
    bpy.context.view_layer.update(); root = bpy.data.objects.new('r', None); bpy.context.collection.objects.link(root)
    pts = lambda: [o.matrix_world @ Vector(c) for o in ms for c in o.bound_box]
    p = pts(); lo = Vector([min(q[i] for q in p) for i in range(3)]); hi = Vector([max(q[i] for q in p) for i in range(3)]); k = size / max(hi - lo); mid = (lo + hi) / 2
    R = Matrix.Rotation(rot[2], 4, 'Z') @ Matrix.Rotation(rot[1], 4, 'Y') @ Matrix.Rotation(rot[0], 4, 'X'); M = R @ Matrix.Scale(k, 4) @ Matrix.Translation(-mid)
    tops = [o for o in new if o.parent is None]
    for o in tops: o.matrix_world = M @ o.matrix_world
    bpy.context.view_layer.update(); z = min(q.z for q in pts())
    for o in tops: o.matrix_world = Matrix.Translation(Vector(at) - Vector((0, 0, z))) @ o.matrix_world
    bpy.context.view_layer.update(); return ms


def mat(name, col, rough=.5, metal=0.0, emit=None, coat=0):
    m = bpy.data.materials.new(name); m.use_nodes = True; b = m.node_tree.nodes['Principled BSDF']; b.inputs['Base Color'].default_value = (*col, 1); b.inputs['Roughness'].default_value = rough; b.inputs['Metallic'].default_value = metal
    if coat: b.inputs['Coat Weight'].default_value = coat
    if emit: b.inputs['Emission Color'].default_value = (*emit[0], 1); b.inputs['Emission Strength'].default_value = emit[1]
    return m


def lathe(name, prof, m, n=128, axis='Y'):
    """A profile (r, y) spun round Y"""
    V, F = [], []
    for i in range(n):
        a = 2 * math.pi * i / n; V += [(r * math.cos(a), y, r * math.sin(a)) for r, y in prof]
    k = len(prof)
    for i in range(n):
        j = (i + 1) % n; F += [(i * k + q, i * k + q + 1, j * k + q + 1, j * k + q) for q in range(k - 1)]
    me = bpy.data.meshes.new(name); me.from_pydata(V, [], F); me.update(); o = bpy.data.objects.new(name, me); bpy.context.collection.objects.link(o); me.materials.append(m); [setattr(p, 'use_smooth', True) for p in me.polygons]; o.modifiers.new('n', 'EDGE_SPLIT').split_angle = .6; return o


def bar(name, size, loc, rot, m, bevel=.01):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc, rotation=rot); o = bpy.context.object; o.scale = size; bpy.ops.object.transform_apply(location=False, rotation=False, scale=True); b = o.modifiers.new('b', 'BEVEL'); b.width = bevel; b.segments = 3; o.data.materials.append(m); return o


def wheel(at=(0, 0, 0), spin=.35, band=(.75, .02, .02)):
    """A racing slick on a ten-spoke rim, 0.68 m across"""
    rub = mat('rub', (.012, .012, .013), .62); rim = mat('rim', (.045, .045, .05), .28, 1.0, coat=.6); red = mat('band', band, .5); hub = mat('hub', (.6, .6, .62), .25, 1.0); P = []
    P.append(lathe('tyre', [(.225, -.13), (.245, -.150), (.285, -.158), (.318, -.150), (.335, -.128), (.340, -.09), (.341, 0), (.340, .09), (.335, .128), (.318, .150), (.285, .158), (.245, .150), (.225, .13)], rub)); P.append(lathe('stripe', [(.292, -.1592), (.306, -.1567)], red)); P.append(lathe('lip', [(.236, -.139), (.228, -.146), (.216, -.142), (.212, -.12), (.205, .02), (.205, .13), (.23, .14)], rim)); P.append(lathe('hub', [(0, -.062), (.028, -.062), (.034, -.052), (.036, -.02), (.075, -.02), (.075, .05)], hub))
    for k in range(10):
        a = k * math.pi / 5 + spin
        for d in (-.10, .10): o = bar('sp', (.150, .030, .016), (.138 * math.cos(a), -.070, .138 * math.sin(a)), (0, -a - d, 0), rim, .005); P.append(o)
    disc = mat('disc', (.35, .34, .33), .35, 1.0); P.append(lathe('disc', [(.07, .0), (.178, .0), (.178, .03), (.07, .03)], disc))
    e = bpy.data.objects.new('w', None); bpy.context.collection.objects.link(e); [setattr(o, 'parent', e) for o in P]; e.location = Vector(at) + Vector((0, 0, .341)); return e


def brake():
    steel = mat('steel', (.55, .54, .53), .30, 1.0); dark = mat('dark', (.02, .02, .022), .35, .6, coat=.5); red = mat('cal', (.62, .012, .012), .22, 0, coat=1.0); lathe('f', [(.115, -.017), (.19, -.017), (.19, .017), (.115, .017), (.115, -.017)], steel, 192); lathe('bell', [(.0, -.05), (.07, -.05), (.082, -.04), (.086, -.012), (.12, -.010), (.12, .008)], dark)
    hole = mat('hole', (.004, .004, .004), .9)
    for ring in range(3):
        for k in range(24):
            a = 2 * math.pi * (k + ring * .33) / 24; r = .131 + ring * .021; bpy.ops.mesh.primitive_cylinder_add(radius=.0036, depth=.0012, location=(r * math.cos(a), -.0172, r * math.sin(a)), rotation=(math.pi / 2, 0, 0), vertices=20); bpy.context.object.data.materials.append(hole)
    for k in range(5): a = 2 * math.pi * k / 5; bpy.ops.mesh.primitive_cylinder_add(radius=.007, depth=.012, location=(.05 * math.cos(a), -.053, .05 * math.sin(a)), rotation=(math.pi / 2, 0, 0)); bpy.context.object.data.materials.append(steel)
    # caliper: an arc of blocks round the rim
    prof = [(.128, -.052), (.205, -.052), (.216, -.040), (.216, .040), (.205, .052), (.128, .052)]; V, F = [], []; n = 28
    for i in range(n + 1): a = math.radians(12 + 62 * i / n); V += [(r * math.cos(a), y, r * math.sin(a)) for r, y in prof]
    k = len(prof)
    for i in range(n): F += [(i * k + q, (i + 1) * k + q, (i + 1) * k + (q + 1) % k, i * k + (q + 1) % k) for q in range(k)]
    F += [tuple(range(k)), tuple(n * k + q for q in range(k))[::-1]]; me = bpy.data.meshes.new('cal'); me.from_pydata(V, [], F); me.update(); o = bpy.data.objects.new('cal', me); bpy.context.collection.objects.link(o); me.materials.append(red); b = o.modifiers.new('b', 'BEVEL'); b.width = .006; b.segments = 3
    for q in (26, 43, 60): a = math.radians(q); bpy.ops.mesh.primitive_cylinder_add(radius=.0135, depth=.006, location=(.168 * math.cos(a), -.054, .168 * math.sin(a)), rotation=(math.pi / 2, 0, 0), vertices=40); bpy.context.object.data.materials.append(red)


def shoot(name, look, frm, lens=70, res=(1100, 800), key=(2, -2, 3), power=60, shadow=False, warm=(1, .93, .84)):
    s = bpy.context.scene; c = bpy.data.cameras.new('c'); c.lens = lens; o = bpy.data.objects.new('c', c); bpy.context.collection.objects.link(o); o.location = frm; o.rotation_euler = (Vector(look) - Vector(frm)).to_track_quat('-Z', 'Y').to_euler(); s.camera = o
    l = bpy.data.lights.new('k', 'AREA'); l.energy = power; l.size = 1.2; l.color = warm; q = bpy.data.objects.new('k', l); bpy.context.collection.objects.link(q); q.location = key; q.rotation_euler = (Vector(look) - Vector(key)).to_track_quat('-Z', 'Y').to_euler()
    if shadow: bpy.ops.mesh.primitive_plane_add(size=20); bpy.context.object.is_shadow_catcher = True
    s.render.resolution_x, s.render.resolution_y = res; s.render.filepath = f'{H}/cut/{name}.png'; t = time.time(); bpy.ops.render.render(write_still=True); print(f'SHOT {name} {time.time() - t:.0f}s')


def bakery():
    """The bakery's table: two cakes behind, croissants piled in front, on an oiled board"""
    wood = mat('board', (.10, .042, .016), .42, coat=.25); bar('board', (2.06, 1.0, .08), (0, -.30, .04), (0, 0, 0), wood, .03); bar('step', (1.96, .86, .44), (0, .42, .22), (0, 0, 0), wood, .03)
    put('carrot_cake', (-.48, .40, .44), .96, (0, 0, .4)); put('strawberry_chocolate_cake', (.50, .40, .44), .92, (0, 0, .5))
    put('croissant', (-.62, -.42, .08), .84, (0, 0, .22)); put('croissant', (.10, -.50, .08), .84, (0, 0, -.12)); put('croissant', (.66, -.36, .08), .80, (0, 0, -.5)); put('croissant', (-.24, -.36, .36), .78, (.12, 0, .4)); put('croissant', (.40, -.34, .36), .74, (.1, 0, -.25))
    shoot('bakery', (0, .0, .48), (.1, -4.3, 1.35), 66, (1300, 950), (-1.8, -2.4, 2.6), 135)
def croissant(): put('croissant', (0, 0, 0), 1.0, (0, 0, .3)); shoot('croissant', (0, 0, .15), (0, -2.8, 1.2), 85, (1000, 640), (-1.6, -1.4, 2.2), 70)
def cake(): put('strawberry_chocolate_cake', (0, 0, 0), 1.0, (0, 0, .5)); shoot('cake', (0, 0, .2), (0, -2.8, 1.1), 80, (900, 800), (-1.6, -1.6, 2.2), 70)
def fruit():
    put('wooden_crate_01', (0, .55, 0), 1.5, (0, 0, .12)); put('food_apple_01', (.0, -.45, 0), .40); put('food_apple_01', (.42, -.40, 0), .38, (0, 0, 1)); put('lemon', (.80, -.42, 0), .36, (0, 0, .4)); put('food_lime_01', (.60, -.75, 0), .30, (0, 0, .8)); put('lemon', (-.52, -.55, 0), .40, (0, 0, 1.2)); put('food_apple_01', (-.26, -.95, 0), .37, (0, 0, 2)); shoot('fruit', (.02, -.1, .32), (.1, -4.4, 1.35), 68, (1300, 850), (-2, -2, 3), 130)
def tools(): put('Drill_01', (-.1, 0, 0), 1.0, (0, 0, -.35)); put('adjustable_wrench', (.55, -.25, 0), .75, (0, 0, .9)); put('ratchet_wrench', (.35, -.5, 0), .7, (0, 0, .35)); shoot('tools', (.12, -.1, .28), (.2, -3.4, 1.15), 66, (1200, 850), (-2, -1.6, 2.6), 100)
def bottle():
    glass = mat('g', (.16, .045, .008), .06, 0, coat=1.0); lab = mat('l', (.72, .03, .03), .5); cream = mat('c', (.92, .80, .50), .55); cap = mat('k', (.9, .62, .08), .25, .9)
    for x, y in ((-.30, .22), (.24, -.06)):
        n = len(bpy.data.objects); a = [lathe('b', [(0, 0), (.14, 0), (.152, .02), (.152, .52), (.146, .58), (.11, .68), (.062, .77), (.052, .84), (.052, .95), (.058, .955), (.058, .975), (.05, .98)], glass), lathe('l', [(.1535, .12), (.1535, .46)], lab), lathe('l2', [(.1545, .19), (.1545, .39)], cream), lathe('l3', [(.1555, .235), (.1555, .345)], lab), lathe('n', [(.0650, .775), (.0560, .84), (.0560, .87)], lab), lathe('cap', [(.0, 1.0), (.050, 1.0), (.062, .985), (.064, .955)], cap)]
        for o in a: o.rotation_euler = (math.pi / 2, 0, 0); o.location = (x, y, 0)
    shoot('bottle', (-.02, 0, .50), (.0, -3.6, .75), 74, (900, 1050), (-1.8, -2.2, 2.2), 90)
def oil(): put('oil_tin', (0, 0, 0), .9, (0, 0, .35)); put('small_oil_can_01', (.72, -.12, 0), .62, (0, 0, -.5)); put('oil_tin', (-.62, .30, 0), .72, (0, 0, -.2)); shoot('oil', (.03, 0, .40), (.1, -3.6, 1.0), 66, (1150, 850), (-2, -2, 2.6), 110)
def lantern(): put('Lantern_01', (0, 0, 0), 1.0, (0, 0, .4)); shoot('lantern', (0, 0, .48), (0, -3.0, .9), 70, (700, 850), (-1.6, -1.6, 2.4), 60)
def can(): put('watering_can_metal_01', (0, 0, 0), 1.0, (0, 0, .5)); shoot('can', (0, 0, .34), (0, -3.0, .95), 72, (1000, 800), (-1.6, -1.6, 2.4), 70)
def radio(): put('vintage_radio_transceiver', (0, 0, 0), 1.0, (0, 0, .35)); shoot('radio', (0, 0, .28), (0, -3.0, .8), 72, (1000, 760), (-1.6, -1.6, 2.4), 70)
def jerry(): put('metal_jerrycan', (0, 0, 0), .9, (0, 0, .5)); put('wooden_crate_01', (.85, .25, 0), .95, (0, 0, -.2)); shoot('jerry', (.35, 0, .36), (.35, -3.6, 1.0), 66, (1150, 800), (-2, -2, 2.6), 110)
def tyre(): wheel(); e = wheel((.52, .34, 0), 1.0); e.rotation_euler[2] = .1; shoot('tyre', (.22, .05, .34), (-1.25, -2.35, .75), 64, (1200, 850), (-2.0, -2.2, 2.2), 90, warm=(1, .97, .94))
def slick(): w = wheel((0, 0, 0)); shoot('slick', (0, 0, .341), (-.62, -2.3, .52), 92, (850, 850), (-1.6, -2.4, 1.8), 70, warm=(1, .97, .94))
def disc(): brake(); shoot('disc', (.01, 0, .0), (-.42, -1.35, .22), 92, (900, 900), (-1.0, -1.4, 1.2), 26, shadow=False, warm=(1, .97, .94))


def garage(n, team, second):
    """A pit garage seen from the lane: 8 m wide, 3.5 m high, 8 m deep, lights on"""
    s = bpy.context.scene; s.world.node_tree.nodes['Background'].inputs[1].default_value = .12; white = mat('w', (.74, .75, .74), .6); grey = mat('fl', (.17, .18, .19), .28, coat=.6); col = mat('t', team, .5); two = mat('t2', second, .5); dark = mat('d', (.02, .02, .022), .5); lit = mat('lit', (1, 1, 1), .5, emit=((1, .97, .92), 9))
    bar('floor', (8, 8, .1), (0, 4, -.05), (0, 0, 0), grey); bar('back', (8, .1, 3.5), (0, 8, 1.75), (0, 0, 0), white); bar('band', (8, .05, 1.0), (0, 7.93, 2.3), (0, 0, 0), col); bar('band2', (8, .05, .14), (0, 7.92, 1.72), (0, 0, 0), two)
    for e in (-1, 1): bar('side', (.1, 8, 3.5), (4.02 * e, 4, 1.75), (0, 0, 0), white); bar('sb', (.05, 8, 1.0), (3.95 * e, 4, 2.3), (0, 0, 0), col); bar('sb2', (.05, 8, .14), (3.94 * e, 4, 1.72), (0, 0, 0), two)
    bar('roof', (8, 8, .1), (0, 4, 3.55), (0, 0, 0), dark)
    for y in (1.4, 3.8, 6.2): [bar('tube', (2.6, .16, .06), (x, y, 3.42), (0, 0, 0), lit, .005) for x in (-2.0, 2.0)]
    put('metal_tool_chest', (-3.2, 6.9, 0), 1.35, (0, 0, .1)); put('tool_cart', (3.3, 5.6, 0), 1.15, (0, 0, -1.4)); bar('desk', (1.8, .6, .9), (2.4, 7.5, .45), (0, 0, 0), dark); bar('scr', (1.0, .04, .55), (2.4, 7.6, 1.35), (0, 0, 0), mat('scr', (.1, .3, .5), .3, emit=((.25, .6, 1), 2.2)), .005)
    for k in range(3): wheel((-3.5, 4.4 - k * .5, 0), k, tuple(second)); wheel((-3.5, 4.4 - k * .5, .69), k + .4, tuple(second))
    if n % 2 == 0: put('covered_car', (-.9 if n == 0 else 1.0, 3.4, 0), 4.6, (0, 0, .06 if n == 0 else math.pi - .05))
    else:
        for x, y in ((-.9, 2.6), (.9, 2.6), (-.9, 4.9), (.9, 4.9)): bar('st', (.22, .22, .5), (x, y, .25), (0, 0, 0), col)
        put('portable_generator', (1.9, 2.0, 0), .8, (0, 0, .4)); put('plastic_monobloc_chair_01', (-.2, 5.9, 0), .85, (0, 0, .5)); put('plastic_monobloc_chair_01', (.7, 6.1, 0), .85, (0, 0, -.4))
    s.cycles.samples = 40; s.render.film_transparent = False; c = bpy.data.cameras.new('c'); c.sensor_width = 36; D = 9.0; c.lens = 36 * D / 8.0; o = bpy.data.objects.new('c', c); bpy.context.collection.objects.link(o); o.location = (0, -D, 1.75); o.rotation_euler = (math.pi / 2, 0, 0); s.camera = o; s.view_settings.exposure = .55
    s.render.resolution_x, s.render.resolution_y = 1024, 448; s.render.filepath = f'{H}/cut/garage{n}.png'; bpy.ops.render.render(write_still=True); print('SHOT garage', n)
def garage0(): garage(0, (.55, .02, .03), (.9, .9, .88))
def garage1(): garage(1, (.02, .06, .32), (.95, .55, .02))
def garage2(): garage(2, (.015, .22, .12), (.9, .75, .08))


for f in want or 'bakery croissant cake fruit tools oil lantern can radio jerry tyre slick disc bottle garage0 garage1 garage2'.split(): reset(); globals()[f]()
