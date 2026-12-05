import adsk.core
import adsk.fusion
import traceback
import os

# =====================================================
# المتغيرات (مم). عدّلي هنا بس لو القياس الفعلي اختلف
# =====================================================
T_PLATE = 3.0            # سمك اللوح
STEM_HALF = 26.25        # نص عرض الساق
STEM_Y0, STEM_Y1 = -86.0, 48.0
BAR_HALF = 50.0
BAR_Y1 = 72.0
R_OUT, R_IN = 5.0, 8.0

WALL_IN, WALL_OUT = 21.25, 26.25
WALL_Y0, WALL_Y1 = -86.0, 11.0
WALL_H = 24.0
BACK_H = 12.0

DECK_Z = T_PLATE + WALL_H            # 27
DECK_X, DECK_T = 45.0, 3.0

MOTOR_HOLE_Y = -20.0                 # قيسيه: بُعد فتحات الموتور ورا المحور
MOTOR_SLOT_W = 3.0                   # عرض سلوت مسمار الموتور
MOTOR_SLOT_L = 8.0                   # طول السلوت على Y (تسامح)
MOTOR_HOLE_Z = (3.5, 20.5)           # فوق الأرضية للوح
SHAFT_Z, SHAFT_D = 12.0, 11.0

DRV_X, DRV_Y = 18.1, (17.4, 53.6)    # L298N مقاس 36.2x36.2 (مقيس)
ARRAY_HOLES = [(-32.5, 60.0), (32.5, 60.0)]
HC_HOLES = [(-20.0, 61.5), (20.0, 61.5)]
BALL_HOLES = [(-17.5, -72.0), (17.5, -72.0)]
SLOT_Y = (-10.0, -79.0)
PILOT = [(-23.75, -75.0), (23.75, -75.0), (-23.75, 5.0), (23.75, 5.0)]

HC_X = 26.0
HC_Y0, HC_Y1, HC_WALL_Y0 = 57.0, 72.0, 65.0
HC_BASE_T, HC_WALL_H = 3.0, 24.0
HC_TRANS_X, HC_TRANS_Z, HC_TRANS_D = 13.0, 18.0, 16.4

EXPORT_STL = True


def run(context):
    ui = None
    try:
        app = adsk.core.Application.get()
        ui = app.userInterface
        design = adsk.fusion.Design.cast(app.activeProduct)
        if not design:
            ui.messageBox('افتحي مساحة Design في Fusion 360 الأول.')
            return

        root = design.rootComponent

        # تنظيف
        while root.features.count > 0:
            root.features.item(root.features.count - 1).deleteMe()
        while root.sketches.count > 0:
            root.sketches.item(root.sketches.count - 1).deleteMe()
        while root.constructionPlanes.count > 0:
            root.constructionPlanes.item(root.constructionPlanes.count - 1).deleteMe()

        xy = root.xYConstructionPlane
        xz = root.xZConstructionPlane
        yz = root.yZConstructionPlane
        extrudes = root.features.extrudeFeatures
        fillets = root.features.filletFeatures
        holes = root.features.holeFeatures
        planes = root.constructionPlanes
        Op = adsk.fusion.FeatureOperations

        def cm(v):
            return v / 10.0

        def pt(x, y, z=0.0):
            return adsk.core.Point3D.create(cm(x), cm(y), cm(z))

        def val(v):
            return adsk.core.ValueInput.createByReal(cm(v))

        def get_body(name):
            for b in root.bRepBodies:
                if b.name == name:
                    return b
            raise Exception('Body not found: ' + name)

        def all_profiles(sk):
            c = adsk.core.ObjectCollection.create()
            for p in sk.profiles:
                c.add(p)
            return c

        def offset_plane(base, d, axis):
            # يتأكد إن المستوى فعلاً عند القيمة d على المحور (0=x,1=y,2=z) بغض النظر عن اتجاه الـ normal
            for sign in (1, -1):
                inp = planes.createInput()
                inp.setByOffset(base, adsk.core.ValueInput.createByReal(cm(d) * sign))
                p = planes.add(inp)
                o = p.geometry.origin
                got = (o.x, o.y, o.z)[axis] * 10.0
                if abs(got - d) < 0.01:
                    return p
                p.deleteMe()
            raise Exception('offset plane failed')

        def planar_face_at_z(body, z):
            for f in body.faces:
                if f.geometry.surfaceType == adsk.core.SurfaceTypes.PlaneSurfaceType:
                    if abs(f.centroid.z - cm(z)) < 1e-5:
                        return f
            return None

        def vertical_edges(body):
            out = []
            for e in body.edges:
                a, b = e.startVertex.geometry, e.endVertex.geometry
                if abs(a.x - b.x) < 1e-5 and abs(a.y - b.y) < 1e-5:
                    out.append(e)
            return out

        def add_slot(sk, cx, cy, length, width):
            s = length - width
            r = width / 2.0
            ls = sk.sketchCurves.sketchLines
            ar = sk.sketchCurves.sketchArcs
            p_tl, p_tr = pt(cx - s / 2, cy + r), pt(cx + s / 2, cy + r)
            p_bl, p_br = pt(cx - s / 2, cy - r), pt(cx + s / 2, cy - r)
            ls.addByTwoPoints(p_tl, p_tr)
            ls.addByTwoPoints(p_bl, p_br)
            ar.addByCenterStartSweep(pt(cx + s / 2, cy), p_br, 3.14159265)
            ar.addByCenterStartSweep(pt(cx - s / 2, cy), p_tl, 3.14159265)

        # ==================== 1) اللوح ====================
        sk = root.sketches.add(xy)
        ls = sk.sketchCurves.sketchLines
        pts = [(-STEM_HALF, STEM_Y0), (STEM_HALF, STEM_Y0), (STEM_HALF, STEM_Y1),
               (BAR_HALF, STEM_Y1), (BAR_HALF, BAR_Y1), (-BAR_HALF, BAR_Y1),
               (-BAR_HALF, STEM_Y1), (-STEM_HALF, STEM_Y1)]
        for i in range(len(pts)):
            a, b = pts[i], pts[(i + 1) % len(pts)]
            ls.addByTwoPoints(pt(a[0], a[1]), pt(b[0], b[1]))

        e = extrudes.createInput(sk.profiles.item(0), Op.NewBodyFeatureOperation)
        e.setDistanceExtent(False, val(T_PLATE))
        base = extrudes.add(e).bodies.item(0)
        base.name = 'Chassis_Base_and_Walls'

        outer_xy = [(-STEM_HALF, STEM_Y0), (STEM_HALF, STEM_Y0), (BAR_HALF, STEM_Y1),
                    (BAR_HALF, BAR_Y1), (-BAR_HALF, BAR_Y1), (-BAR_HALF, STEM_Y1)]
        inner_xy = [(STEM_HALF, STEM_Y1), (-STEM_HALF, STEM_Y1)]
        oc = adsk.core.ObjectCollection.create()
        ic = adsk.core.ObjectCollection.create()
        for ed in vertical_edges(base):
            g = ed.startVertex.geometry
            x, y = g.x * 10.0, g.y * 10.0
            if any(abs(x - a) < 0.1 and abs(y - b) < 0.1 for a, b in outer_xy):
                oc.add(ed)
            if any(abs(x - a) < 0.1 and abs(y - b) < 0.1 for a, b in inner_xy):
                ic.add(ed)
        fi = fillets.createInput()
        fi.addConstantRadiusEdgeSet(oc, val(R_OUT), True)
        fillets.add(fi)
        fi = fillets.createInput()
        fi.addConstantRadiusEdgeSet(ic, val(R_IN), True)
        fillets.add(fi)

        # ==================== 2) فتحات اللوح ====================
        base = get_body('Chassis_Base_and_Walls')
        sk = root.sketches.add(xy)
        cc = sk.sketchCurves.sketchCircles
        for sx in (-DRV_X, DRV_X):
            for dy in DRV_Y:
                cc.addByCenterRadius(pt(sx, dy), cm(1.7))
        for (x, y) in ARRAY_HOLES + HC_HOLES:
            cc.addByCenterRadius(pt(x, y), cm(1.7))
        for sy in SLOT_Y:
            add_slot(sk, 0.0, sy, 22.0, 3.0)

        e = extrudes.createInput(all_profiles(sk), Op.CutFeatureOperation)
        e.setAllExtent(adsk.fusion.ExtentDirections.PositiveExtentDirection)
        e.participantBodies = [base]
        extrudes.add(e)

        # ==================== 3) فتحتين البلية (countersink) ====================
        base = get_body('Chassis_Base_and_Walls')
        face = planar_face_at_z(base, T_PLATE)
        if face:
            sk = root.sketches.add(face)
            col = adsk.core.ObjectCollection.create()
            for (x, y) in BALL_HOLES:
                col.add(sk.sketchPoints.add(sk.modelToSketchSpace(pt(x, y, T_PLATE))))
            hi = holes.createCountersinkInput(val(3.4), val(6.4),
                                              adsk.core.ValueInput.createByString('90 deg'))
            hi.setPositionBySketchPoints(col)
            hi.setAllExtent(adsk.fusion.ExtentDirections.PositiveExtentDirection)
            holes.add(hi)

        # ==================== 4) الجدران ====================
        pz3 = offset_plane(xy, T_PLATE, 2)
        R = R_OUT
        k = R * (1 - 0.70710678)   # لتحديد منتصف القوس
        sk = root.sketches.add(pz3)
        lns = sk.sketchCurves.sketchLines
        arcs = sk.sketchCurves.sketchArcs
        for s in (1, -1):
            xi, xo = s * WALL_IN, s * WALL_OUT
            cy_arc = WALL_Y0 + R
            l1 = lns.addByTwoPoints(pt(xi, WALL_Y0), pt(xi, WALL_Y1))
            l2 = lns.addByTwoPoints(l1.endSketchPoint, pt(xo, WALL_Y1))
            l3 = lns.addByTwoPoints(l2.endSketchPoint, pt(xo, cy_arc))
            # القوس بنفس فيليه اللوح (مركزه عند x=xi, y=WALL_Y0+R)
            mid = pt(xi + s * R * 0.70710678, cy_arc - R * 0.70710678)
            arcs.addByThreePoints(l3.endSketchPoint, mid, l1.startSketchPoint)

        e = extrudes.createInput(all_profiles(sk), Op.JoinFeatureOperation)
        e.setDistanceExtent(False, val(WALL_H))
        e.participantBodies = [get_body('Chassis_Base_and_Walls')]
        extrudes.add(e)

        sk = root.sketches.add(pz3)
        sk.sketchCurves.sketchLines.addTwoPointRectangle(pt(-WALL_IN, WALL_Y0), pt(WALL_IN, WALL_Y0 + 2.5))
        e = extrudes.createInput(sk.profiles.item(0), Op.JoinFeatureOperation)
        e.setDistanceExtent(False, val(BACK_H))
        e.participantBodies = [get_body('Chassis_Base_and_Walls')]
        extrudes.add(e)

        # ==================== 5) Pilot في قمة الجدران ====================
        pz27 = offset_plane(xy, DECK_Z, 2)
        sk = root.sketches.add(pz27)
        for (x, y) in PILOT:
            sk.sketchCurves.sketchCircles.addByCenterRadius(pt(x, y), cm(1.35))
        e = extrudes.createInput(all_profiles(sk), Op.CutFeatureOperation)
        e.setSymmetricExtent(val(16.0), True)     # 8 مم لتحت (وفوق مفيش حاجة لسه)
        e.participantBodies = [get_body('Chassis_Base_and_Walls')]
        extrudes.add(e)

        # ==================== 6) فتحات الموتور والمحور (كل جدار لوحده) ====================
        for s in (1, -1):
            xc = s * (WALL_IN + WALL_OUT) / 2.0
            pyz = offset_plane(yz, xc, 0)
            sk = root.sketches.add(pyz)
            cc = sk.sketchCurves.sketchCircles
            sl = sk.sketchCurves.sketchLines
            sa = sk.sketchCurves.sketchArcs
            hs = (MOTOR_SLOT_L - MOTOR_SLOT_W) / 2.0
            r = MOTOR_SLOT_W / 2.0
            for z in MOTOR_HOLE_Z:
                m = lambda u, v: sk.modelToSketchSpace(pt(xc, u, v))
                y0 = MOTOR_HOLE_Y
                sl.addByTwoPoints(m(y0 - hs, z + r), m(y0 + hs, z + r))
                sl.addByTwoPoints(m(y0 - hs, z - r), m(y0 + hs, z - r))
                sa.addByThreePoints(m(y0 + hs, z - r), m(y0 + hs + r, z), m(y0 + hs, z + r))
                sa.addByThreePoints(m(y0 - hs, z + r), m(y0 - hs - r, z), m(y0 - hs, z - r))
            cc.addByCenterRadius(sk.modelToSketchSpace(pt(xc, 0.0, SHAFT_Z)), cm(SHAFT_D / 2))
            e = extrudes.createInput(all_profiles(sk), Op.CutFeatureOperation)
            e.setSymmetricExtent(val(WALL_OUT - WALL_IN + 0.2), True)
            e.participantBodies = [get_body('Chassis_Base_and_Walls')]
            extrudes.add(e)

        # ==================== 7) الـ Deck ====================
        sk = root.sketches.add(pz27)
        sk.sketchCurves.sketchLines.addTwoPointRectangle(pt(-DECK_X, WALL_Y0), pt(DECK_X, WALL_Y1))
        e = extrudes.createInput(sk.profiles.item(0), Op.NewBodyFeatureOperation)
        e.setDistanceExtent(False, val(DECK_T))
        deck = extrudes.add(e).bodies.item(0)
        deck.name = 'Electronics_Deck'

        deck = get_body('Electronics_Deck')
        dc = adsk.core.ObjectCollection.create()
        for ed in vertical_edges(deck):
            dc.add(ed)
        fi = fillets.createInput()
        fi.addConstantRadiusEdgeSet(dc, val(R_OUT), True)
        fillets.add(fi)

        deck = get_body('Electronics_Deck')
        face = planar_face_at_z(deck, DECK_Z + DECK_T)
        if face:
            sk = root.sketches.add(face)
            col = adsk.core.ObjectCollection.create()
            for (x, y) in PILOT:
                col.add(sk.sketchPoints.add(sk.modelToSketchSpace(pt(x, y, DECK_Z + DECK_T))))
            hi = holes.createCountersinkInput(val(3.4), val(6.4),
                                              adsk.core.ValueInput.createByString('90 deg'))
            hi.setPositionBySketchPoints(col)
            hi.setDistanceExtent(val(DECK_T + 0.5))
            hi.participantBodies = [deck]
            holes.add(hi)

        # ==================== 8) حامل HC-SR04 ====================
        sk = root.sketches.add(pz3)
        sk.sketchCurves.sketchLines.addTwoPointRectangle(pt(-HC_X, HC_Y0), pt(HC_X, HC_Y1))
        e = extrudes.createInput(sk.profiles.item(0), Op.NewBodyFeatureOperation)
        e.setDistanceExtent(False, val(HC_BASE_T))
        hc = extrudes.add(e).bodies.item(0)
        hc.name = 'HCSR04_Holder'

        pz6 = offset_plane(xy, T_PLATE + HC_BASE_T, 2)
        sk = root.sketches.add(pz6)
        sk.sketchCurves.sketchLines.addTwoPointRectangle(pt(-HC_X, HC_WALL_Y0), pt(HC_X, HC_Y1))
        e = extrudes.createInput(sk.profiles.item(0), Op.JoinFeatureOperation)
        e.setDistanceExtent(False, val(HC_WALL_H))
        e.participantBodies = [get_body('HCSR04_Holder')]
        extrudes.add(e)

        # فتحتين الـ transducers (من مستوى في نص الجدار، قص من الجهتين)
        y_mid = (HC_WALL_Y0 + HC_Y1) / 2.0
        pxz = offset_plane(xz, y_mid, 1)
        sk = root.sketches.add(pxz)
        for s in (-1, 1):
            sk.sketchCurves.sketchCircles.addByCenterRadius(
                sk.modelToSketchSpace(pt(s * HC_TRANS_X, y_mid, HC_TRANS_Z)), cm(HC_TRANS_D / 2))
        e = extrudes.createInput(all_profiles(sk), Op.CutFeatureOperation)
        e.setSymmetricExtent(val((HC_Y1 - HC_WALL_Y0) + 6.0), True)
        e.participantBodies = [get_body('HCSR04_Holder')]
        extrudes.add(e)

        # فتحتين تثبيت الحامل (M3) في القاعدة
        sk = root.sketches.add(pz3)
        for (x, y) in HC_HOLES:
            sk.sketchCurves.sketchCircles.addByCenterRadius(pt(x, y), cm(1.7))
        e = extrudes.createInput(all_profiles(sk), Op.CutFeatureOperation)
        e.setSymmetricExtent(val(10.0), True)
        e.participantBodies = [get_body('HCSR04_Holder')]
        extrudes.add(e)

        # ==================== 9) فحوصات وتصدير ====================
        names = ['Chassis_Base_and_Walls', 'Electronics_Deck', 'HCSR04_Holder']
        report = ['عدد الـ Bodies: {} (المطلوب 3)'.format(root.bRepBodies.count)]
        for n in names:
            b = get_body(n)
            bb = b.boundingBox
            report.append('{}: {:.1f} x {:.1f} x {:.1f} مم'.format(
                n, (bb.maxPoint.x - bb.minPoint.x) * 10, (bb.maxPoint.y - bb.minPoint.y) * 10,
                (bb.maxPoint.z - bb.minPoint.z) * 10))

        try:
            col = adsk.core.ObjectCollection.create()
            for n in names:
                col.add(get_body(n))
            res = design.analyzeInterference(design.createInterferenceInput(col))
            report.append('تداخلات: {}'.format(res.count))
        except Exception:
            report.append('فحص التداخل: شغّليه يدوي (Inspect > Interference)')

        if EXPORT_STL:
            try:
                folder = os.path.join(os.path.expanduser('~'), 'Documents', 'LineFollower_STL')
                os.makedirs(folder, exist_ok=True)
                for n in names:
                    o = design.exportManager.createSTLExportOptions(get_body(n), os.path.join(folder, n + '.stl'))
                    o.meshRefinement = adsk.fusion.MeshRefinementSettings.MeshRefinementHigh
                    o.sendToPrintUtility = False
                    design.exportManager.execute(o)
                report.append('STL اتصدّر في: ' + folder)
            except Exception:
                report.append('التصدير التلقائي فشل: صدّري يدوي (Save As Mesh)')

        app.activeViewport.fit()
        ui.messageBox('\n'.join(report))

    except Exception:
        if ui:
            ui.messageBox('خطأ في التنفيذ:\n{}'.format(traceback.format_exc()))
