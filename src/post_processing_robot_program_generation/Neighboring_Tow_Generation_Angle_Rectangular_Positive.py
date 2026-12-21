"""Straight-fiber and VAT neighboring tow generation for planar AFP molds.

Import a regularized TCP trajectory in robot-base coordinates, translate its
centerline in the calibrated mold plane, clip to the selected rectangular
region, and construct nominal physical tape ribbons using local normals.
Preserves imported TCP orientations (SLERP at clipped endpoints).
Offline geometry only; exported poses require independent robot validation.
Dependencies: numpy, pandas, scipy, matplotlib, openpyxl, shapely.
"""
import json
import hashlib
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as PlotPolygon
from scipy.spatial.transform import Rotation, Slerp
from shapely.geometry import Polygon, LineString, box
from shapely.ops import unary_union

# ===================== USER INPUTS =====================
REGULARIZATION_FOLDER = Path(r"C:\Users\Regularization_Folder")
REFERENCE_FILE = REGULARIZATION_FOLDER / "Regularized_Reference_Path.json"
OUTPUT_FOLDER_NAME = "Generated_Neighboring_Tow3"  # relative to the selected regularization folder
IMPORT_MOLD_GEOMETRY = True
IMPORT_FIBER_SETTINGS = True
OVERWRITE_EXISTING = True  # reuse output folder and replace generated tow files
# AUTO: straight -> perpendicular; curved -> transverse mold axis.
# ANGLE: use a single user-assigned straight fiber angle (any signed angle).
# AUTO: infer direction from the imported reference (recommended for VAT).
# X, Y, NORMAL_CHORD, CUSTOM: explicit fixed translation direction.
PATH_TYPE = "ANGLE"  # fallback only; imported ANGLE, VAT or CUSTOM by default
SHIFT_DIRECTION = "ANGLE"  # internal straight-mode setting
VAT_SHIFT_DIRECTION = "AUTO"  # X for Y-progressing VAT; Y for X-progressing VAT
VAT_ALLOW_TANGENT_EXTENSION = False  # opt in only for verified straight end continuations
VAT_END_EXTENSION_M = 0.100  # used only when option above is True
FIBER_ANGLE_DEG = -45.0
ANGLE_TOLERANCE_DEG = 0.1  # verify imported straight reference agrees
CUSTOM_SHIFT_VECTOR = (1., 0.)
STRAIGHT_TOLERANCE_M = 1e-5
SHIFT_DISTANCE = 0.0127  # translation pitch [m]
TAPE_WIDTH = 0.0127      # physical width normal to centerline [m]
REFERENCE_SHIFT_X_M = 0.010  # optional design translation [m]
REFERENCE_SHIFT_Y_M = 0.0
# Explicit physical bounds [m]: xmin,xmax,ymin,ymax.
# Bounds and calibration match path regularization; verify measured bounds.
MOLD_BOUNDS_M = None  # only supply measured bounds if IMPORT_MOLD_GEOMETRY=False
EXTRA_COVERAGE_PERCENT = 15.0  # percentage extension for VAT/CUSTOM only
STRAIGHT_EXTRA_END_MARGIN_M = 0.0  # optional extra length along the tow beyond coverage, per end
STRAIGHT_ALIGN_REGULAR_ENDS = True  # align normal tow centerline ends on straight guide lines
AUTO_ALIGN_MASTER = False  # preserve regularized master location by default
TARGET_TOW_COUNT = None  # automatic; explicit count is a preference, not a forced undercoverage
AUTO_ALLOW_EXTRA_TOW = True  # allow extra tow when fixed master phase requires it
EXTEND_EDGE_TOWS = True
EDGE_TOW_COUNT = 3
EXTRA_FULL_TOWS = 1  # visualization candidates only, not final trajectories
DT = 0.015  # output timestamp increment, not validated speed
SHOW_PLOTS = True
# Display conventions match path regularization. No reflection of robot poses.
PLOT_VIEWS = ("XY", "Y_minus_X")  # original XY and 90-degree clockwise rotation
TAPE_GRAY_INTENSITY = 0.15
TAPE_FILL_ALPHA = 0.65
SHOW_TAPE_NUMBERS = True
SHOW_CENTERLINE_ON_TAPE_PLOT = True
FIGURE6_EXTRA_AREA_PERCENT = 0.0  # display only; set 12.0 to show the optional enlarged outline in Figure 6
FIGURE6_SHOW_CENTERLINE_END_OUTLINE = True  # rectangular guide through regular tow endpoints only
P0_B = np.array([-0.34323, -0.28510, 0.02325])
Px_B = np.array([-0.34324, -0.56537, 0.02713])
Py_B = np.array([-0.04431, -0.28509, 0.02402])
IMPORTED_GEOMETRY = {}
IMPORTED_FIBER_SETTINGS = {}
POSE_COLUMNS = ["time", "x", "y", "z", "rx", "ry", "rz"]


def unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    if not np.isfinite(n) or n < 1e-12:
        raise ValueError("Invalid direction vector.")
    return v / n


def mold_frame():
    x = unit(Px_B - P0_B)
    z = unit(np.cross(x, Py_B - P0_B))
    return np.column_stack((x, unit(np.cross(z, x)), z))


def station(p):
    return np.r_[0., np.cumsum(np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1))]


def load_reference(frame):
    df = pd.DataFrame(json.loads(REFERENCE_FILE.read_text(encoding="utf-8-sig")))
    a = df[POSE_COLUMNS].to_numpy(float)
    if len(a) < 2 or not np.isfinite(a).all():
        raise ValueError("Reference must contain at least two finite TCP poses.")
    p = (a[:, 1:4] - P0_B) @ frame
    keep = np.r_[True, np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1) > 1e-12]
    p, rv = p[keep], a[keep, 4:7]
    if len(p) < 2 or np.ptp(p[:, 2]) > 0.0001:
        raise ValueError("A nondegenerate planar reference (Z variation <= 0.1 mm) is required.")
    if not LineString(p[:, :2]).is_simple:
        raise ValueError("Self-intersecting reference is unsupported.")
    return p, rv


def bounds():
    xmin,xmax,ymin,ymax = map(float,MOLD_BOUNDS_M)
    if not np.isfinite([xmin,xmax,ymin,ymax]).all() or xmax<=xmin or ymax<=ymin:
        raise ValueError("Invalid mold bounds.")
    return xmin,xmax,ymin,ymax


def corners(b):
    a,c,d,e = b
    return np.array([[a,d],[c,d],[c,e],[a,e],[a,d]])


def choose_direction(p):
    t = unit(p[-1,:2]-p[0,:2])
    normal = np.array([t[1],-t[0]])
    straight = np.max(np.abs((p[:,:2]-p[0,:2])@normal)) <= STRAIGHT_TOLERANCE_M
    mode = SHIFT_DIRECTION.upper()
    if mode == "AUTO":
        mode = "NORMAL_CHORD" if straight else ("X" if abs(t[1]) >= abs(t[0]) else "Y")
    if mode == "ANGLE":
        if not straight or not np.isfinite(FIBER_ANGLE_DEG):
            raise ValueError("ANGLE mode requires a straight reference and finite fiber angle. Use AUTO for VAT.")
        theta = np.deg2rad(FIBER_ANGLE_DEG)
        tangent = np.array([np.sin(theta), np.cos(theta)])
        mismatch = np.rad2deg(np.arccos(np.clip(abs(np.dot(t, tangent)), 0., 1.)))
        if mismatch > ANGLE_TOLERANCE_DEG:
            raise ValueError(f"Assigned fiber angle does not match imported reference (difference {mismatch:.3f} deg). Regularize the reference at the desired angle first.")
        v = np.array([tangent[1], -tangent[0]])
    options = {"X": (1.,0.), "Y": (0.,1.), "NORMAL_CHORD": normal, "CUSTOM": CUSTOM_SHIFT_VECTOR}
    if mode != "ANGLE":
        if mode not in options:
            raise ValueError("Invalid SHIFT_DIRECTION.")
        v = unit(options[mode])
    if np.dot(v,normal) < 0 and mode == "NORMAL_CHORD":
        v = -v
    # All segments must advance in the direction transverse to translation.
    transverse = np.array([-v[1],v[0]])
    delta = np.diff(p[:,:2],axis=0) @ transverse
    if not (np.all(delta > 1e-10) or np.all(delta < -1e-10)):
        raise ValueError("Reference must be monotonic transverse to shift direction. Choose a different direction or split the curve.")
    return v, straight, mode


def extend_straight(p, rv, b, v, kmin, kmax):
    # Only collinear continuation; no extrapolation of curved steering laws.
    t = unit(p[-1,:2]-p[0,:2])
    qs = np.concatenate([(corners(b)-p[0,:2]-k*SHIFT_DISTANCE*v)@t for k in (kmin,kmax)])
    span = (p[-1,:2]-p[0,:2])@t
    lo, hi = min(0.,qs.min()), max(span,qs.max())
    # Keep the original sample positions and rotations unchanged.
    if lo < -1e-9:
        p = np.vstack((np.r_[p[0,:2]+lo*t,p[0,2]],p)); rv = np.vstack((rv[0],rv))
    if hi > span+1e-9:
        p = np.vstack((p,np.r_[p[-1,:2]+(hi-span)*t,p[-1,2]])); rv = np.vstack((rv,rv[-1]))
    return p,rv


def shift_range(p,v,b):
    # Bound translations by projection onto v; complete even for diagonal shifts.
    q = corners(b)@v
    r = p[:,:2]@v
    return int(np.floor((q.min()-r.max())/SHIFT_DISTANCE))-1, int(np.ceil((q.max()-r.min())/SHIFT_DISTANCE))+1


def clip_segment(a,c,b):
    xmin,xmax,ymin,ymax=b
    d=c-a; lo,hi=0.,1.
    for q,r in ((-d[0],a[0]-xmin),(d[0],xmax-a[0]),(-d[1],a[1]-ymin),(d[1],ymax-a[1])):
        if abs(q)<1e-14:
            if r < -1e-12: return None
        elif q<0: lo=max(lo,r/q)
        else: hi=min(hi,r/q)
        if lo>hi: return None
    return lo,hi


def clipped_intervals(p,b):
    s=station(p); intervals=[]
    for i in range(len(p)-1):
        u=clip_segment(p[i],p[i+1],b)
        if u is None: continue
        lo,hi=s[i]+np.array(u)*(s[i+1]-s[i])
        if hi-lo<1e-10: continue
        if intervals and lo<=intervals[-1][1]+1e-10:
            intervals[-1]=(intervals[-1][0],hi)
        else: intervals.append((lo,hi))
    return intervals


def sample_interval(p,rv,lo,hi):
    s=station(p)
    # Include all original vertices and exact clipped endpoints; subdivide long extensions.
    step=0.002
    q=np.sort(np.r_[lo,s[(s>lo+1e-10)&(s<hi-1e-10)],hi])
    q=np.unique(np.concatenate([np.linspace(a,b,max(2,int(np.ceil((b-a)/step))+1)) for a,b in zip(q[:-1],q[1:])]))
    q=np.clip(q,s[0],s[-1]); q=np.unique(q)
    pos=np.column_stack([np.interp(q,s,p[:,i]) for i in range(3)])
    rot=Slerp(s,Rotation.from_rotvec(rv))(q).as_rotvec()
    return pos,rot


def tape_polygon(p):
    if PATH_TYPE.upper() in ("VAT","CUSTOM"):
        xy=p[:,:2]; ss=station(p)
        t=np.gradient(xy,ss,axis=0); t/=np.linalg.norm(t,axis=1)[:,None]
        n=np.column_stack((t[:,1],-t[:,0]))
        poly=Polygon(np.vstack((xy+TAPE_WIDTH/2*n,(xy-TAPE_WIDTH/2*n)[::-1])))
        if not poly.is_valid or poly.area<=0: raise ValueError("Invalid VAT ribbon; check curvature and sampling.")
        return poly
    # Flat-ended, constant-width ribbon for a collinear centerline.
    xy = p[[0,-1], :2]
    t = unit(xy[1]-xy[0]); n = np.array([t[1],-t[0]])
    a,b = xy + TAPE_WIDTH/2*n
    c,d = xy - TAPE_WIDTH/2*n
    return Polygon([a,b,d,c])


def export_pose(p,rv,frame,file):
    a=np.column_stack((np.arange(len(p))*DT,p@frame.T+P0_B,rv))
    file.write_text(json.dumps(pd.DataFrame(a,columns=POSE_COLUMNS).to_dict("records"),indent=4,allow_nan=False))


def region(b):
    return box(b[0],b[2],b[1],b[3])


def build_trimmed(full, rv, b):
    result = []
    for k,p in full.items():
        intervals = clipped_intervals(p,b)
        outside = not intervals
        if outside:
            # A fixed-phase edge ribbon can intersect the mold even though its
            # centerline does not. Project that footprint onto the same line.
            t = unit(p[-1,:2]-p[0,:2]); n = np.array([t[1],-t[0]])
            origin = p[0,:2]; L = station(p)[-1]
            ribbon = Polygon([origin-TAPE_WIDTH/2*n, origin+L*t-TAPE_WIDTH/2*n,
                              origin+L*t+TAPE_WIDTH/2*n, origin+TAPE_WIDTH/2*n])
            footprint = region(b).intersection(ribbon)
            if footprint.area <= 1e-15:
                continue
            q = (np.asarray(footprint.convex_hull.exterior.coords)-origin)@t
            lo,hi = max(0.,q.min()),min(L,q.max())
            if hi-lo <= 1e-10:
                continue
            intervals = [(lo,hi)]
            warnings.warn(f'Tow shift {k}: centerline outside original mold; tape edge covers mold. Verify support and roller contact before execution.')
        for lo,hi in intervals:
            pp,rr=sample_interval(p,rv,lo,hi)
            result.append(dict(k=k,p=pp,rv=rr,polygon=tape_polygon(pp),centerline_outside_mold=outside))
    for i,a in enumerate(result,1): a['number']=i
    return result


def plan_indices(master, v, b):
    d,w = SHIFT_DISTANCE,TAPE_WIDTH
    q = corners(b) @ v
    low,high = q.min(),q.max()
    if d > w + 1e-12:
        raise ValueError('Spacing exceeds tape width; transverse gaps cannot be eliminated.')
    minimum = max(1,int(np.ceil((high-low-w)/d-1e-10))+1)
    n = minimum if TARGET_TOW_COUNT is None else TARGET_TOW_COUNT
    if not isinstance(n,int) or isinstance(n,bool) or n < 1:
        raise ValueError('TARGET_TOW_COUNT must be None or a positive integer.')
    if n < minimum:
        warnings.warn(f'Requested {n} tows is insufficient; using nominal minimum {minimum}.')
        n = minimum
    anchor=float(master[0,:2]@v)
    if not AUTO_ALIGN_MASTER:
        # Closest first and last lattice centers whose ribbons cover both edges.
        kmin=int(np.floor((low+w/2-anchor)/d+1e-10))
        kmax=max(kmin,int(np.ceil((high-w/2-anchor)/d-1e-10)))
        count=kmax-kmin+1
        if count > n and not AUTO_ALLOW_EXTRA_TOW:
            raise ValueError(f'Fixed master needs {count} tows; enable AUTO_ALLOW_EXTRA_TOW or AUTO_ALIGN_MASTER.')
        if count != n:
            warnings.warn(f'Fixed master phase requires {count} tows instead of {n}; retaining master position.')
        return kmin,kmax,0.,minimum
    eps=1e-9
    first_min=max(high-w/2-(n-1)*d,low+eps)
    first_max=min(low+w/2,high-eps-(n-1)*d)
    if first_min>first_max+1e-12:
        warnings.warn('Requested count cannot fit; using nominal minimum.')
        n=minimum
        first_min=max(high-w/2-(n-1)*d,low+eps)
        first_max=min(low+w/2,high-eps-(n-1)*d)
    if first_min>first_max+1e-12:
        raise ValueError('No feasible centered arrangement for these tape dimensions.')
    k0=int(round(((first_min+first_max)/2-anchor)/d))
    candidates=[]
    for k in range(k0-2,k0+3):
        q0=anchor+k*d
        shift=float(np.clip(q0,first_min,first_max)-q0)
        candidates.append((abs(shift),k,shift))
    _,k,shift=min(candidates)
    return k,k+n-1,shift,minimum


def enlarged_design_bounds(b):
    """Centered area allowance, preserving the original rectangular aspect ratio."""
    if not np.isfinite(FIGURE6_EXTRA_AREA_PERCENT) or FIGURE6_EXTRA_AREA_PERCENT < 0:
        raise ValueError("FIGURE6_EXTRA_AREA_PERCENT must be finite and nonnegative.")
    xmin, xmax, ymin, ymax = b
    scale = np.sqrt(1.0 + FIGURE6_EXTRA_AREA_PERCENT / 100.0)
    xc, yc = (xmin+xmax)/2, (ymin+ymax)/2
    hx, hy = (xmax-xmin)*scale/2, (ymax-ymin)*scale/2
    return xc-hx, xc+hx, yc-hy, yc+hy


def straight_footprint_limits(p, b):
    """Exact along-tow extent of the rectangular region within an infinite tape ribbon."""
    origin = p[0, :2]
    t = unit(p[-1, :2] - origin)
    n = np.array([t[1], -t[0]])
    delta = corners(b)[:-1] - origin
    # Express the region in along-tow (q) and normal (r) coordinates.
    poly = np.column_stack((delta@t, delta@n))
    # Clip the convex rectangle to the tape-width slab. This accounts for
    # perpendicular tape cuts, not just the centerline crossing.
    for bound, sign in ((-TAPE_WIDTH/2, 1.), (TAPE_WIDTH/2, -1.)):
        if len(poly) == 0:
            break
        clipped = []
        for a, c in zip(poly, np.roll(poly, -1, axis=0)):
            fa, fc = sign*(a[1]-bound), sign*(c[1]-bound)
            if fa >= 0.:
                clipped.append(a)
            if (fa >= 0.) != (fc >= 0.):
                clipped.append(a + (c-a)*fa/(fa-fc))
        poly = np.asarray(clipped, float).reshape(-1, 2)
    if len(poly) == 0:
        raise ValueError("A selected tow ribbon has no overlap with the original plate.")
    return float(poly[:,0].min()), float(poly[:,0].max())


def straight_endpoint_guide_bounds(p, b):
    """Smallest axis-aligned guide rectangle containing the tape-footprint projections."""
    t = unit(p[-1,:2] - p[0,:2])
    n = np.array([t[1], -t[0]])
    # A point in the tape projects to the centerline by at most half a
    # tape width along n. This pad ensures the finite tow covers its full
    # original-plate footprint, and gives shared straight cap locations.
    pad = TAPE_WIDTH/2 * np.abs(n) + STRAIGHT_EXTRA_END_MARGIN_M * np.abs(t) + 1e-9
    xmin,xmax,ymin,ymax = b
    return xmin-pad[0],xmax+pad[0],ymin-pad[1],ymax+pad[1]


def straight_guide_limits(p, b):
    """Intersect the existing infinite centerline with the guide rectangle."""
    origin = p[0,:2]
    t = unit(p[-1,:2] - origin)
    guide = straight_endpoint_guide_bounds(p, b)
    limits = (corners(guide)-origin)@t
    q0, q1 = limits.min()-1e-8, limits.max()+1e-8
    a, c = origin+q0*t, origin+q1*t
    interval = clip_segment(a,c,guide)
    if interval is None:
        raise ValueError("Selected straight tow misses its endpoint guide; check the reference alignment.")
    lo, hi = q0 + np.asarray(interval)*(q1-q0)
    return float(lo),float(hi)


def extend_final_tows(trimmed, b):
    """Minimum individual end extensions for complete original-plate coverage."""
    if not np.isfinite(STRAIGHT_EXTRA_END_MARGIN_M) or STRAIGHT_EXTRA_END_MARGIN_M < 0:
        raise ValueError("STRAIGHT_EXTRA_END_MARGIN_M must be finite and nonnegative.")
    # Only the original plate controls actual geometry. Do not use the
    # optional enlarged display boundary or change the selected tow lattice.
    design = b
    lengths = [station(a['p'])[-1] for a in trimmed]
    count = EDGE_TOW_COUNT
    if EXTEND_EDGE_TOWS:
        if not isinstance(count,int) or count<1:
            raise ValueError("Invalid EDGE_TOW_COUNT.")
        count = min(count,max(0,(len(trimmed)-2)//2))
        if count != EDGE_TOW_COUNT:
            warnings.warn(f"Small mold: reduced edge extension count to {count}.")
    starts, ends = [], []
    for a, L in zip(trimmed, lengths):
        lo, hi = straight_footprint_limits(a['p'], design)
        if STRAIGHT_ALIGN_REGULAR_ENDS:
            # Align regular centerline ends along straight, coverage-based
            # guide lines. Never shorten the required original footprint.
            guide_lo, guide_hi = straight_guide_limits(a['p'], design)
            lo, hi = min(lo, guide_lo), max(hi, guide_hi)
        else:
            # Minimum-only rule (no common end alignment). Numerical guard
            # is solely for floating-point roundoff.
            margin = STRAIGHT_EXTRA_END_MARGIN_M + 1e-9
            lo, hi = lo - margin, hi + margin
        starts.append(max(0., -lo))
        ends.append(max(0., hi-L))
    needed = [L+s+e for L,s,e in zip(lengths,starts,ends)]
    targets, refs = needed.copy(), [None]*len(trimmed)
    if EXTEND_EDGE_TOWS and count:
        # Preserve the existing corner groups; match the fourth tow (or the
        # maximum required footprint length if a corner tow needs more).
        groups = [(list(range(count)), count),
                  (list(range(len(trimmed)-count,len(trimmed))),len(trimmed)-count-1)]
        for ids, ref in groups:
            group_target = max(needed[j] for j in ids+[ref])
            for j in ids+[ref]:
                targets[j] = group_target
            for j in ids:
                refs[j] = trimmed[ref]['number']
    final = []
    for i,a in enumerate(trimmed):
        p, rv, L = a['p'], a['rv'], lengths[i]
        t = unit(p[-1,:2]-p[0,:2])
        # Only corner groups receive additional equal-length extension.
        add = max(0., targets[i]-needed[i])/2
        e0, e1 = starts[i]+add, ends[i]+add
        pts, rots = [p], [rv]
        if e0 > 1e-10:
            pts.insert(0,np.r_[p[0,:2]-e0*t,p[0,2]][None,:])
            rots.insert(0,rv[:1])
        if e1 > 1e-10:
            pts.append(np.r_[p[-1,:2]+e1*t,p[-1,2]][None,:])
            rots.append(rv[-1:])
        pp, rr = np.vstack(pts), np.vstack(rots)
        if e0 > 1e-10 or e1 > 1e-10:
            pp,rr = sample_interval(pp,rr,0.,station(pp)[-1])
        final.append(dict(a,p=pp,rv=rr,polygon=tape_polygon(pp),
                          length_before_edge_extension_mm=L*1000,
                          edge_target_tow=refs[i],edge_target_length_mm=targets[i]*1000,
                          extension_each_end_mm=e0*1000 if np.isclose(e0,e1,rtol=0.,atol=1e-9) else None,
                          extension_start_mm=e0*1000,extension_end_mm=e1*1000))
    # Verify each final finite tape reaches the exact longitudinal limits
    # of its infinite ribbon's footprint on the original plate.
    for a in final:
        lo, hi = straight_footprint_limits(a['p'], b)
        L = station(a['p'])[-1]
        if lo < -1e-8 or hi > L+1e-8:
            raise ValueError(f"Tow {a['number']} does not cover its complete original-plate footprint.")
    print("Straight tow ends: original-plate ribbon coverage verified.")
    if STRAIGHT_ALIGN_REGULAR_ENDS:
        print("Regular centerline endpoints aligned to straight guide lines; corner groups retain their longer lengths.")
    print(f"Optional additional end margin: {STRAIGHT_EXTRA_END_MARGIN_M*1000:.3f} mm.")
    if EXTEND_EDGE_TOWS:
        print(f"First and last {count} corner tows matched to the corresponding neighboring tow length.")
    return final


def coverage(tows,b):
    mold=region(b)
    pieces=[a['polygon'].intersection(mold) for a in tows]
    union=unary_union(pieces)
    overlap=unary_union([pieces[i].intersection(pieces[j]) for i in range(len(pieces)) for j in range(i) if pieces[i].intersects(pieces[j])])
    return dict(covered_percent=100*union.area/mold.area,
                uncovered_percent=max(0.,100*(mold.area-union.area)/mold.area),
                overlap_percent=100*overlap.area/mold.area)


def plot_stages(out,reference,master,full,trimmed,final,original,enlarged):
    plt.rcParams.update({'font.family':'serif','font.size':14,'savefig.dpi':300})
    for view in PLOT_VIEWS:
        def xy(p):
            p=np.asarray(p)*1000
            if view=='YX': return p[:,[1,0]]
            if view=='Y_minus_X': return np.column_stack((p[:,1],-p[:,0]))
            if view=='XY': return p[:,:2]
            raise ValueError('Use YX, Y_minus_X or XY for mold plots.')
        labels={'YX':(r'$Y_M$ [mm]',r'$X_M$ [mm]'),'Y_minus_X':(r'$Y_M$ [mm]',r'$-X_M$ [mm]'),'XY':(r'$X_M$ [mm]',r'$Y_M$ [mm]')}
        # Keep figures 1, 2, 3, 4, 7, 8 in the original eight-figure order.
        # Omit the unreflected extended tape and reflected trimmed centerlines.
        stages = (5, 6) if view == "Y_minus_X" else ((2, 3, 4, 5) if view in ("XY", "YX") else range(2, 7))
        for stage in stages:
            is_figure6 = (stage == 6 and view == "Y_minus_X")
            fig,ax=plt.subplots(figsize=(6,5))
            if stage==2:
                # Draw the master beneath the dashed reference so both remain
                # visible even when the optional reference shift is zero.
                ax.plot(*xy(reference).T,'b--',lw=2,label='Regularized reference path',zorder=6)
                ax.plot(*xy(master).T,color='#614051',lw=3,label='Shifted reference path',zorder=5)
            elif stage==3:
                for k,p in full.items():
                    ax.plot(*xy(p).T,color='red' if k==0 else '#2051B3',lw=2 if k==0 else .8,label='Reference centerline' if k==0 else None)
            else:
                items=trimmed if stage<6 else final
                for a in items:
                    if stage>=5:
                        ax.add_patch(PlotPolygon(xy(np.asarray(a['polygon'].exterior.coords)),closed=True,facecolor=str(TAPE_GRAY_INTENSITY),edgecolor='black',lw=.6,alpha=TAPE_FILL_ALPHA))
                    if stage==4 or SHOW_CENTERLINE_ON_TAPE_PLOT:
                        ax.plot(*xy(a['p']).T,color='red' if a['k']==0 else ('black' if stage>=5 else '#2051B3'),lw=1.8 if a['k']==0 else .7,ls='--' if stage>=5 else '-',label='Reference centerline' if a['k']==0 else None)
                    if SHOW_TAPE_NUMBERS:
                        mid=xy(a['p'])[len(a['p'])//2];ax.text(*mid,str(a['number']),fontsize=9 if is_figure6 else 7,ha='center',va='center')
            ax.plot(*xy(corners(original)).T,'k-',lw=2.5,label='Mold boundary' if IMPORTED_GEOMETRY.get('region_type')=='planned_laminate' else 'Mold boundary',zorder=10)
            # Figure 6: a rectangular dashed guide through the regular
            # aligned tow endpoints. Ignore the longer corner tows when
            # drawing the guide; their actual lengths are not changed.
            if is_figure6 and FIGURE6_SHOW_CENTERLINE_END_OUTLINE and final and PATH_TYPE.upper() == "ANGLE":
                guide_bounds = straight_endpoint_guide_bounds(master, original)
                ax.plot(*xy(corners(guide_bounds)).T, color="black", linestyle="--",
                        lw=2.0, label="Regular extended centerline boundary",
                        zorder=12)
            # Optional Figure 6 outline is visual only. Trajectories
            # are based exclusively on the original plate footprint.
            if is_figure6 and FIGURE6_EXTRA_AREA_PERCENT > 0:
                display_bounds = enlarged_design_bounds(original)
                ax.plot(*xy(corners(display_bounds)).T, color="black",
                        linestyle="--", lw=2.0,
                        label=f"Enlarged region: {FIGURE6_EXTRA_AREA_PERCENT:g}% extra area",
                        zorder=11)
            names=['Regularized_and_Master_Path','Full_Centerlines','Trimmed_Centerlines','Physical_Tows_Original','Physical_Tows_Extended']
            ax.set(xlabel=labels[view][0],ylabel=labels[view][1])
            ax.set_aspect('equal',adjustable='box')
            ax.autoscale_view()
            ax.grid(alpha=.2)
            if not is_figure6:
                ax.legend(fontsize=9,loc='best')
            fig.tight_layout()
            fig.savefig(out/f'{stage-1:02d}_{names[stage-2]}_{view}.png',bbox_inches='tight')
            if not SHOW_PLOTS: plt.close(fig)
    if SHOW_PLOTS: plt.show()
    plt.close('all')


def vat_geometry(master, rv, b):
    """Translate the imported VAT law; never rotate or move the master automatically."""
    direction=VAT_SHIFT_DIRECTION.upper()
    if direction=='AUTO' and PATH_TYPE.upper()=='VAT' and IMPORTED_FIBER_SETTINGS.get('progression_direction') in ('+X','-X','+Y','-Y'):
        direction='X' if IMPORTED_FIBER_SETTINGS['progression_direction'] in ('+Y','-Y') else 'Y'
    if direction=='AUTO':
        chord=master[-1,:2]-master[0,:2]
        direction='X' if abs(chord[1])>=abs(chord[0]) else 'Y' 
    if direction not in ('X','Y'): raise ValueError('VAT_SHIFT_DIRECTION must be X or Y.')
    v=np.array([1.,0.]) if direction=='X' else np.array([0.,1.])
    transverse=1 if direction=='X' else 0
    delta=np.diff(master[:,transverse])
    if not (np.all(delta>1e-10) or np.all(delta<-1e-10)):
        raise ValueError('VAT reference must progress monotonically transverse to its shift axis.')
    p=master.copy(); rr=rv.copy()
    if VAT_ALLOW_TANGENT_EXTENSION:
        e=VAT_END_EXTENSION_M
        if not np.isfinite(e) or e<=0: raise ValueError('Invalid VAT_END_EXTENSION_M.')
        t0=unit(p[1,:2]-p[0,:2]); t1=unit(p[-1,:2]-p[-2,:2])
        p=np.vstack((np.r_[p[0,:2]-e*t0,p[0,2]],p,np.r_[p[-1,:2]+e*t1,p[-1,2]]))
        rr=np.vstack((rr[0],rr,rr[-1]))
        warnings.warn('VAT tangent continuation enabled: verify end steering and support.')
    kmin,kmax=shift_range(p,v,b)
    if kmax-kmin>5000: raise ValueError('Too many VAT candidates.')
    full={k:p+np.r_[k*SHIFT_DISTANCE*v,0.] for k in range(min(0,kmin-EXTRA_FULL_TOWS),max(0,kmax+EXTRA_FULL_TOWS)+1)}
    trimmed=[]; source={}
    for k,pp in full.items():
        intervals=clipped_intervals(pp,b)
        if len(intervals)>1: raise ValueError(f'VAT tow {k} has disconnected mold intersections; split path explicitly.')
        if not intervals:
            if tape_polygon(pp).intersection(region(b)).area > 1e-12:
                warnings.warn(f"Curved candidate {k}: tape intersects plate but centerline does not; omitted. Check coverage and support.")
            continue
        lo,hi=intervals[0]; a,r=sample_interval(pp,rr,lo,hi)
        trimmed.append(dict(k=k,p=a,rv=r,polygon=tape_polygon(a),centerline_outside_mold=False,number=len(trimmed)+1))
        source[k]=(lo,hi)
    if not trimmed: raise ValueError('No VAT centerline intersects mold.')
    lengths=[source[a['k']][1]-source[a['k']][0] for a in trimmed]
    targets=[L*(1+EXTRA_COVERAGE_PERCENT/100) for L in lengths]; refs=[None]*len(trimmed)
    count=EDGE_TOW_COUNT
    if EXTEND_EDGE_TOWS:
        if not isinstance(count,int) or count<1: raise ValueError('Invalid EDGE_TOW_COUNT.')
        count=min(count,max(0,(len(trimmed)-2)//2))
        if count!=EDGE_TOW_COUNT: warnings.warn(f'Small mold: reduced VAT edge extension count to {count}.')
        for ids,ref in ([(range(count),count),(range(len(trimmed)-count,len(trimmed)),len(trimmed)-count-1)] if count else []):
            for i in ids: targets[i]=max(targets[i],targets[ref]); refs[i]=trimmed[ref]['number']
    final=[]
    for i,a in enumerate(trimmed):
        pp=full[a['k']]; lo,hi=source[a['k']]; total=station(pp)[-1]
        missing=max(0.,targets[i]-lengths[i]); start=min(lo,missing/2); end=min(total-hi,missing-start); start=min(lo,missing-end)
        if start+end<missing-1e-8: warnings.warn(f"VAT tow {a['number']}: insufficient imported extension; target length not reached. Supply a longer regularized curve.")
        pos,rot=sample_interval(pp,rr,lo-start,hi+end)
        final.append(dict(a,p=pos,rv=rot,polygon=tape_polygon(pos),length_before_edge_extension_mm=lengths[i]*1000,edge_target_tow=refs[i],edge_target_length_mm=targets[i]*1000,extension_start_mm=start*1000,extension_end_mm=end*1000))
    return v,full,rr,trimmed,final


def import_setup():
    global P0_B,Px_B,Py_B,MOLD_BOUNDS_M,PATH_TYPE,FIBER_ANGLE_DEG,VAT_SHIFT_DIRECTION,IMPORTED_GEOMETRY,IMPORTED_FIBER_SETTINGS
    IMPORTED_GEOMETRY = {}
    IMPORTED_FIBER_SETTINGS = {}
    digest=hashlib.sha256(REFERENCE_FILE.read_bytes()).hexdigest()
    def read_verified(name):
        path=REFERENCE_FILE.parent/name
        if not path.is_file(): raise FileNotFoundError(f"Missing {path}; run updated regularization first or explicitly disable relevant import.")
        obj=json.loads(path.read_text(encoding="utf-8"))
        if obj.get("reference_sha256")!=digest: raise ValueError(f"{name} does not match the selected reference JSON. Rerun regularization.")
        return obj
    if IMPORT_MOLD_GEOMETRY:
        g=read_verified("Mold_Geometry.json")
        IMPORTED_GEOMETRY = g
        if not g.get("bounds_verified", False):
            warnings.warn("Imported plate is not independently verified. Check physical tooling support before execution.")
        print(f"Imported region: {g.get('region_type', 'unspecified')}; entry edge: {g.get('selected_entry_edge')}")
        MOLD_BOUNDS_M=tuple(g["bounds_m"])
        P0_B,Px_B,Py_B=(np.asarray(g[k],float) for k in ("p0_B_m","px_B_m","py_B_m"))
        np.testing.assert_allclose(mold_frame(),g["R_BM"],atol=1e-10,rtol=0)
    elif MOLD_BOUNDS_M is None:
        raise ValueError("Supply measured mold bounds and calibration when disabling geometry import.")
    if IMPORT_FIBER_SETTINGS:
        settings=read_verified("Regularization_Settings.json")
        IMPORTED_FIBER_SETTINGS = settings
        if IMPORT_MOLD_GEOMETRY and "mold_bounds_m" in settings:
            np.testing.assert_allclose(MOLD_BOUNDS_M, settings["mold_bounds_m"], atol=1e-10, rtol=0)
        PATH_TYPE=settings["path_type"].upper()
        FIBER_ANGLE_DEG=settings["fiber_angle_deg"]
        np.testing.assert_allclose(mold_frame(),settings["R_BM"],atol=1e-10,rtol=0)
        np.testing.assert_allclose(P0_B,settings["p0_B_m"],atol=1e-10,rtol=0)
    print(f"Imported path type: {PATH_TYPE}; mold bounds [m]: {MOLD_BOUNDS_M}")
    return digest


def main():
    reference_digest=import_setup()
    if PATH_TYPE.upper() in ("VAT", "CUSTOM") and (AUTO_ALIGN_MASTER or TARGET_TOW_COUNT is not None):
        warnings.warn("Curved mode uses fixed master and geometric tow selection; straight count/alignment options are ignored.")
    if PATH_TYPE.upper() not in ('ANGLE','VAT','CUSTOM'): raise ValueError('PATH_TYPE must be ANGLE, VAT or CUSTOM.')
    if not np.isfinite([SHIFT_DISTANCE,TAPE_WIDTH,DT,EXTRA_COVERAGE_PERCENT]).all() or min(SHIFT_DISTANCE,TAPE_WIDTH,DT)<=0 or EXTRA_COVERAGE_PERCENT<0:
        raise ValueError('Invalid spacing, width, timing or extension.')
    frame=mold_frame(); reference,rv=load_reference(frame)
    original=bounds()
    if PATH_TYPE.upper() in ('VAT','CUSTOM'):
        master=reference+np.array([REFERENCE_SHIFT_X_M,REFERENCE_SHIFT_Y_M,0.])
        v,full,ext_rv,trimmed,final=vat_geometry(master,rv,original)
        auto_shift=0.; minimum=None
    else:
        v,straight,mode=choose_direction(reference)
        # Require actual perpendicular spacing rather than an approximate angle.
        t=unit(reference[-1,:2]-reference[0,:2]); actual_normal=np.array([t[1],-t[0]])
        if np.dot(actual_normal,v)<0: actual_normal=-actual_normal
        v=actual_normal
        if np.max(np.abs((reference[:,:2]-reference[0,:2])@v))>1e-8:
            raise ValueError('Reference must be exactly collinear; regularize it first.')
        master=reference+np.array([REFERENCE_SHIFT_X_M,REFERENCE_SHIFT_Y_M,0.])
        kmin,kmax,auto_shift,minimum=plan_indices(master,v,original)
        master=master+np.r_[auto_shift*v,0.]
        print(f'Minimum nominal count: {minimum}; selected: {kmax-kmin+1}; automatic normal shift: {auto_shift*1000:.3f} mm')
        extended,ext_rv=extend_straight(master,rv,original,v,kmin,kmax)
        full={k:extended+np.r_[k*SHIFT_DISTANCE*v,0.] for k in range(kmin-EXTRA_FULL_TOWS,kmax+EXTRA_FULL_TOWS+1)}
        selected={k:full[k] for k in range(kmin,kmax+1)}
        trimmed=build_trimmed(selected,ext_rv,original)
        if len(trimmed)!=kmax-kmin+1: raise ValueError('Selected count does not match actual clipped paths.')
        final=extend_final_tows(trimmed,original)
    enlarged=original  # no change to mold geometry
    out=REFERENCE_FILE.parent/OUTPUT_FOLDER_NAME
    out.mkdir(parents=True,exist_ok=True)
    dirs={name:out/name for name in ['Full_Tows','Trimmed_Original_Tows','Trimmed_Extended_Tows']}
    # Only remove trajectory files generated by this script, not unrelated JSON.
    existing = []
    for name, folder in dirs.items():
        folder.mkdir(parents=True, exist_ok=True)
        pattern = "TOW_SHIFT_*.json" if name == "Full_Tows" else "TOW_*_robot_path.json"
        existing.extend(folder.glob(pattern))
    legacy=out/'Trimmed_Enlarged_Tows'
    existing.extend(legacy.glob('TOW_*_robot_path.json'))
    existing.extend(out.glob('05_Physical_Tows_Enlarged_*.png'))
    # Remove only the two omitted figures from previous runs.
    for name in ('05_Physical_Tows_Extended_YX.png',
                 '03_Trimmed_Centerlines_Y_minus_X.png',
                 '05_Physical_Tows_Extended_XY.png',
                 '01_Regularized_and_Master_Path_YX.png',
                 '02_Full_Centerlines_YX.png',
                 '03_Trimmed_Centerlines_YX.png',
                 '04_Physical_Tows_Original_YX.png'):
        old_plot = out / name
        if old_plot.is_file():
            existing.append(old_plot)
    if existing and not OVERWRITE_EXISTING:
        raise FileExistsError('Use a fresh output folder or set OVERWRITE_EXISTING=True.')
    for old_file in existing:
        old_file.unlink()
    if existing:
        print(f"Removed {len(existing)} previously generated output files.")
    export_pose(master,rv,frame,out/'Shifted_Reference_Master.json')
    for k,p in full.items(): export_pose(p,ext_rv,frame,dirs['Full_Tows']/f'TOW_SHIFT_{k:+05d}.json')
    rows=[];edges=[]
    for name,items in [('Trimmed_Original_Tows',trimmed),('Trimmed_Extended_Tows',final)]:
        for a in items:
            filename=f"TOW_{a['number']:03d}_robot_path.json"
            export_pose(a['p'],a['rv'],frame,dirs[name]/filename)
            rows.append(dict(stage=name,tow=a['number'],shift_index=a['k'],is_master=a['k']==0,centerline_outside_mold=a['centerline_outside_mold'],length_mm=station(a['p'])[-1]*1000,points=len(a['p']),length_before_edge_extension_mm=a.get('length_before_edge_extension_mm',station(a['p'])[-1]*1000),edge_target_tow=a.get('edge_target_tow'),edge_target_length_mm=a.get('edge_target_length_mm'),extension_shortfall_mm=max(0.,a.get('edge_target_length_mm',station(a['p'])[-1]*1000)-station(a['p'])[-1]*1000),extension_each_end_mm=a.get('extension_each_end_mm',0.),extension_start_mm=a.get('extension_start_mm',a.get('extension_each_end_mm',0.)),extension_end_mm=a.get('extension_end_mm',a.get('extension_each_end_mm',0.)),file=filename))
            for x,y in a['polygon'].exterior.coords: edges.append(dict(stage=name,tow=a['number'],x_M_mm=x*1000,y_M_mm=y*1000))
    pd.DataFrame(rows).to_excel(out/'Tow_Summary.xlsx',index=False)
    pd.DataFrame(edges).to_csv(out/'Physical_Tape_Boundaries.csv',index=False)
    stats=pd.DataFrame([dict(stage='Original trimming',**coverage(trimmed,original)),dict(stage='Longitudinal extension',**coverage(final,original))])
    stats.to_csv(out/'Nominal_Tape_Coverage.csv',index=False)
    (out/'Tow_Generation_Settings.json').write_text(json.dumps(dict(reference_sha256=reference_digest,source_region_type=IMPORTED_GEOMETRY.get("region_type"),source_bounds_verified=IMPORTED_GEOMETRY.get("bounds_verified"),selected_entry_edge=IMPORTED_GEOMETRY.get("selected_entry_edge"),first_raw_point_xy_m=IMPORTED_GEOMETRY.get("first_raw_point_xy_m"),preferred_entry_axis=IMPORTED_GEOMETRY.get("preferred_entry_axis"),vat_design_progression_length_m=IMPORTED_FIBER_SETTINGS.get("vat_design_progression_length_m"),import_mold_geometry=IMPORT_MOLD_GEOMETRY,import_fiber_settings=IMPORT_FIBER_SETTINGS,mold_length_x_m=original[1]-original[0],mold_length_y_m=original[3]-original[2],mold_area_m2=(original[1]-original[0])*(original[3]-original[2]),path_type=PATH_TYPE,vat_shift_direction=VAT_SHIFT_DIRECTION,vat_allow_tangent_extension=VAT_ALLOW_TANGENT_EXTENSION,fiber_angle_deg=FIBER_ANGLE_DEG if PATH_TYPE.upper()=="ANGLE" else None,original_bounds_m=original,auto_normal_shift_m=auto_shift,minimum_tow_count=minimum,final_tow_count=len(final),auto_align_master=AUTO_ALIGN_MASTER,auto_allow_extra_tow=AUTO_ALLOW_EXTRA_TOW,requested_tow_count=TARGET_TOW_COUNT,outside_centerline_tows=[a['number'] for a in final if a['centerline_outside_mold']],extra_coverage_percent=EXTRA_COVERAGE_PERCENT,straight_extra_end_margin_m=STRAIGHT_EXTRA_END_MARGIN_M if PATH_TYPE.upper()=="ANGLE" else None,straight_align_regular_ends=STRAIGHT_ALIGN_REGULAR_ENDS if PATH_TYPE.upper()=="ANGLE" else None,straight_end_region_area_increase_percent=0.0 if PATH_TYPE.upper()=="ANGLE" else None,straight_end_region_bounds_m=original if PATH_TYPE.upper()=="ANGLE" else None,figure6_display_area_increase_percent=FIGURE6_EXTRA_AREA_PERCENT,shift_direction=v.tolist(),spacing_m=SHIFT_DISTANCE,tape_width_m=TAPE_WIDTH,reference_shift_m=[REFERENCE_SHIFT_X_M,REFERENCE_SHIFT_Y_M],R_BM=frame.tolist(),P0_B=P0_B.tolist(),extend_edge_tows=EXTEND_EDGE_TOWS,edge_tow_count=EDGE_TOW_COUNT),indent=4))
    plot_stages(out,reference,master,full,trimmed,final,original,enlarged)
    print(stats.to_string(index=False))
    print(f'Original tows: {len(trimmed)}; extended tows: {len(final)}; saved to {out}')
    if stats.iloc[-1].uncovered_percent>0.001: warnings.warn('Nominal gaps remain; check spacing and tape width.')
    print('Extended paths extend outside the original mold: offline geometry only. Verify physical support, TCP, IK, collision, timing and force before use.')
    return out


if __name__=='__main__':
    main()
