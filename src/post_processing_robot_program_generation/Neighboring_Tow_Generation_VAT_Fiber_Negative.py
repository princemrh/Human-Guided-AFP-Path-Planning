"""Straight-fiber and VAT neighboring tow generation for planar AFP molds.

Import a regularized TCP trajectory in robot-base coordinates, translate its
centerline in the calibrated mold plane, clip to the original and (for VAT
or custom paths) enlarged rectangular design regions, and construct nominal
physical tape ribbons using local normals. The enlarged region is a planning
allowance, not a change to the measured physical mold.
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
OUTPUT_FOLDER_NAME = "Generated_Neighboring_Tow2"  # relative to the selected regularization folder
IMPORT_MOLD_GEOMETRY = True
IMPORT_FIBER_SETTINGS = True
OVERWRITE_EXISTING = True  # reuse output folder and replace generated tow files
# AUTO: straight -> perpendicular; curved -> transverse mold axis.
# ANGLE: use a single user-assigned straight fiber angle (any signed angle).
# AUTO: infer direction from the imported reference (recommended for VAT).
# X, Y, NORMAL_CHORD, CUSTOM: explicit fixed translation direction.
PATH_TYPE = "VAT"  # fallback only; imported ANGLE, VAT or CUSTOM by default
SHIFT_DIRECTION = "AUTO"  # straight-mode setting; VAT uses VAT_SHIFT_DIRECTION
VAT_SHIFT_DIRECTION = "AUTO"  # X for Y-progressing VAT; Y for X-progressing VAT
VAT_AUTO_EXTEND_TO_ENLARGED_BOUNDARY = True  # VAT only: extend a working copy, not the source file
VAT_MAX_AUTO_EXTENSION_M = 0.050  # maximum automatic tangent length per end [m]
VAT_ALLOW_TANGENT_EXTENSION = False  # separate optional fixed-length manual extension
VAT_END_EXTENSION_M = 0.100  # used only when option above is True
FIBER_ANGLE_DEG = 45.0
ANGLE_TOLERANCE_DEG = 0.1  # verify imported straight reference agrees
CUSTOM_SHIFT_VECTOR = (1., 0.)
STRAIGHT_TOLERANCE_M = 1e-5
SHIFT_DISTANCE = 0.0127  # translation pitch [m]
TAPE_WIDTH = 0.0127      # physical width normal to centerline [m]
REFERENCE_SHIFT_X_M = 0.0  # optional design translation [m]
REFERENCE_SHIFT_Y_M = 0.0
# Explicit physical bounds [m]: xmin,xmax,ymin,ymax.
# Bounds and calibration match path regularization; verify measured bounds.
MOLD_BOUNDS_M = None  # only supply measured bounds if IMPORT_MOLD_GEOMETRY=False
MOLD_AREA_INCREASE_PERCENT = 12.0  # VAT/CUSTOM design area increase, preserving aspect ratio
REQUIRE_ENLARGED_BOUNDARY_CONTACT = True  # both clipped centerline endpoints must touch the design boundary
BOUNDARY_CONTACT_TOLERANCE_M = 1e-6  # geometric tolerance: 0.001 mm
EXTRA_COVERAGE_PERCENT = 5.0  # no extra longitudinal extension beyond the enlarged region
AUTO_ALIGN_MASTER = False  # preserve regularized master location by default
TARGET_TOW_COUNT = None  # automatic; explicit count is a preference, not a forced undercoverage
AUTO_ALLOW_EXTRA_TOW = True  # allow extra tow when fixed master phase requires it
EXTEND_EDGE_TOWS = True  # extend only first and last EDGE_TOW_COUNT tows
EDGE_TOW_COUNT = 2  # match the fourth tow from each side
EXTRA_FULL_TOWS = 1  # visualization candidates only, not final trajectories
DT = 0.015  # output timestamp increment, not validated speed
SHOW_PLOTS = True
# Display conventions match path regularization. No reflection of robot poses.
PLOT_VIEWS = ("XY", "Y_minus_X")  # original XY and 90-degree clockwise rotation
TAPE_GRAY_INTENSITY = 0.15
TAPE_FILL_ALPHA = 0.65
SHOW_TAPE_NUMBERS = True
SHOW_CENTERLINE_ON_TAPE_PLOT = True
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


def enlarge_bounds(b, percent):
    """Centered rectangle enlargement by area, preserving its aspect ratio."""
    xmin, xmax, ymin, ymax = map(float, b)
    if (not np.isfinite([xmin, xmax, ymin, ymax, percent]).all()
            or xmax <= xmin or ymax <= ymin or percent < 0):
        raise ValueError("Invalid mold bounds or area increase.")
    scale = np.sqrt(1.0 + percent / 100.0)
    xc, yc = (xmin + xmax) / 2, (ymin + ymax) / 2
    hx, hy = (xmax - xmin) * scale / 2, (ymax - ymin) * scale / 2
    return xc - hx, xc + hx, yc - hy, yc + hy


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


def endpoint_boundary_errors(p, b):
    """Distance of each endpoint to the nearest rectangular boundary [m]."""
    xmin, xmax, ymin, ymax = b
    xy = np.asarray(p)[[0, -1], :2]
    x, y = xy.T
    # Closest point on each of the four finite boundary segments.
    cx = np.clip(x, xmin, xmax)
    cy = np.clip(y, ymin, ymax)
    distances = np.column_stack((
        np.hypot(x - xmin, y - cy),
        np.hypot(x - xmax, y - cy),
        np.hypot(x - cx, y - ymin),
        np.hypot(x - cx, y - ymax),
    ))
    return distances.min(axis=1)


def validate_enlarged_contact(tows, b):
    """Require true boundary intersections, rather than accepting a short reference."""
    if not np.isfinite(BOUNDARY_CONTACT_TOLERANCE_M) or BOUNDARY_CONTACT_TOLERANCE_M <= 0:
        raise ValueError("BOUNDARY_CONTACT_TOLERANCE_M must be positive and finite.")
    incomplete = []
    for a in tows:
        errors = endpoint_boundary_errors(a["p"], b)
        a["start_boundary_error_mm"] = float(errors[0] * 1000)
        a["end_boundary_error_mm"] = float(errors[1] * 1000)
        a["touches_enlarged_boundary"] = bool(np.all(errors <= BOUNDARY_CONTACT_TOLERANCE_M))
        if not a["touches_enlarged_boundary"]:
            incomplete.append((a["number"], *errors * 1000))
    if incomplete:
        preview = "; ".join(f"tow {n}: start {e0:.3f} mm, end {e1:.3f} mm"
                            for n, e0, e1 in incomplete[:6])
        msg = (f"{len(incomplete)} tow(s) do not reach both enlarged boundary intersections "
               f"({preview}). Check VAT_AUTO_EXTEND_TO_ENLARGED_BOUNDARY and reference alignment. "
               "Verify the intended end steering and tooling support before execution.")
        if REQUIRE_ENLARGED_BOUNDARY_CONTACT:
            raise ValueError(msg)
        warnings.warn(msg)
    return len(tows) - len(incomplete)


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


def extend_final_tows(trimmed, b):
    # Extend along existing tangent, preserving all original samples and attitudes.
    lengths=[station(a['p'])[-1] for a in trimmed]
    count=EDGE_TOW_COUNT
    if EXTEND_EDGE_TOWS:
        if not isinstance(count,int) or count<1: raise ValueError("Invalid EDGE_TOW_COUNT.")
        count=min(count,max(0,(len(trimmed)-2)//2))
        if count!=EDGE_TOW_COUNT: warnings.warn(f"Small mold: reduced edge extension count to {count}.")
    factor=1+EXTRA_COVERAGE_PERCENT/100
    # Determine exact longitudinal extent of each tape footprint on the mold.
    # This can require more than 15% for short corner paths.
    mold=region(b); needed=[]
    for a,L in zip(trimmed,lengths):
        p=a['p']; t=unit(p[-1,:2]-p[0,:2]); normal=np.array([t[1],-t[0]])
        span=max(np.ptp(corners(b)@t),L)+TAPE_WIDTH
        origin=p[0,:2]
        ribbon=Polygon([origin-span*t-TAPE_WIDTH/2*normal,origin+span*t-TAPE_WIDTH/2*normal,origin+span*t+TAPE_WIDTH/2*normal,origin-span*t+TAPE_WIDTH/2*normal])
        footprint=mold.intersection(ribbon)
        if footprint.is_empty or footprint.area<=0: extra=0.
        else:
            coords=np.asarray(footprint.convex_hull.exterior.coords)
            q=(coords-origin)@t
            extra=max(0.,-q.min(),q.max()-L)
        needed.append(max(L*factor,L+2*extra+2e-9))
    targets=needed.copy(); refs=[None]*len(trimmed)
    if EXTEND_EDGE_TOWS and count:
        for indices,ref in [(list(range(count)),count),(list(range(len(trimmed)-count,len(trimmed))),len(trimmed)-count-1)]:
            # If necessary increase the fourth strip too, so all four match and cover.
            target=max(needed[i] for i in indices+[ref])
            for i in indices+[ref]: targets[i]=target
            for i in indices: refs[i]=trimmed[ref]['number']
    final=[]
    for i,a in enumerate(trimmed):
        p=a['p']; rv=a['rv']; L=lengths[i]; t=unit(p[-1,:2]-p[0,:2]); e=max(0.,(targets[i]-L)/2)
        if e>1e-10:
            pp=np.vstack((np.r_[p[0,:2]-e*t,p[0,2]],p,np.r_[p[-1,:2]+e*t,p[-1,2]]))
            rr=np.vstack((rv[0],rv,rv[-1]))
            pp,rr=sample_interval(pp,rr,0.,station(pp)[-1])
        else: pp,rr=p.copy(),rv.copy()
        final.append(dict(a,p=pp,rv=rr,polygon=tape_polygon(pp),length_before_edge_extension_mm=L*1000,edge_target_tow=refs[i],edge_target_length_mm=targets[i]*1000,extension_each_end_mm=e*1000))
    return final


def coverage(tows,b):
    mold=region(b)
    pieces=[a['polygon'].intersection(mold) for a in tows]
    union=unary_union(pieces)
    overlap=unary_union([pieces[i].intersection(pieces[j]) for i in range(len(pieces)) for j in range(i) if pieces[i].intersects(pieces[j])])
    return dict(covered_percent=100*union.area/mold.area,
                uncovered_percent=max(0.,100*(mold.area-union.area)/mold.area),
                overlap_percent=100*overlap.area/mold.area)


def plot_stages(out,reference,master,full,trimmed,final,original,enlarged,trimmed_enlarged=None):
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
        if trimmed_enlarged is not None:
            stages = tuple(stages) + (7,)
        for stage in stages:
            # With the default XY and Y_minus_X views, this is Figure 8.
            # Earlier plots retain the original black mold boundary only.
            show_enlarged_boundary = (stage == 7 and view == "Y_minus_X")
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
                # Figure 5 (enlarged XY) shows the pre-extension clipping.
                # Figure 8 shows the completed edge-extended VAT layout.
                if stage == 7:
                    items = final if show_enlarged_boundary else trimmed_enlarged
                else:
                    items = trimmed if stage < 6 else final
                for a in items:
                    if stage>=5:
                        ax.add_patch(PlotPolygon(xy(np.asarray(a['polygon'].exterior.coords)),closed=True,facecolor=str(TAPE_GRAY_INTENSITY),edgecolor='black',lw=.6,alpha=TAPE_FILL_ALPHA))
                    if stage==4 or SHOW_CENTERLINE_ON_TAPE_PLOT:
                        ax.plot(*xy(a['p']).T,color='red' if a['k']==0 else ('black' if stage>=5 else '#2051B3'),lw=1.8 if a['k']==0 else .7,ls='--' if stage>=5 else '-',label='Reference centerline' if a['k']==0 else None)
                    if SHOW_TAPE_NUMBERS:
                        mid=xy(a['p'])[len(a['p'])//2];ax.text(*mid,str(a['number']),fontsize=9,ha='center',va='center')
            width_mm = (original[1] - original[0]) * 1000
            length_mm = (original[3] - original[2]) * 1000
            ax.plot(*xy(corners(original)).T, color="black", linestyle="-",
                    lw=2.5, label=f"Original plate: {width_mm:g} × {length_mm:g} mm",
                    zorder=10)
            if show_enlarged_boundary and final:
                # Plot-only guide: each straight side is based on the actual
                # extended regular tow endpoints, not the nominal 12% outline.
                # Ignore longer corner tows; do not change any trajectory.
                trimmed_by_k = {a["k"]: a for a in trimmed_enlarged}
                regular = [a for a in final if a.get("edge_target_tow") is None]
                if not regular:
                    regular = final
                edge_samples = [[], [], [], []]  # Xmin, Xmax, Ymin, Ymax
                xmin, xmax, ymin, ymax = enlarged
                for a in regular:
                    base = trimmed_by_k.get(a["k"])
                    if base is None:
                        continue
                    for idx in (0, -1):
                        bx, by = base["p"][idx, :2]
                        endpoint = a["p"][idx, :2]
                        # Identify the pre-extension clipping edge exactly;
                        # use the corresponding FINAL endpoint for the guide.
                        distances = [abs(bx-xmin), abs(bx-xmax),
                                     abs(by-ymin), abs(by-ymax)]
                        side = int(np.argmin(distances))
                        edge_samples[side].append(float(endpoint[0 if side < 2 else 1]))
                # VAT endpoints may be noncollinear after length extension:
                # a median per side keeps the boundary straight without
                # inventing new endpoints. If no regular endpoint exists on
                # a side, retain its original clipping-boundary coordinate.
                endpoint_guide = tuple(float(np.median(values)) if values else float(fallback)
                                       for values, fallback in zip(edge_samples, enlarged))
                # Equal normal offset on all four sides, derived from the
                # mean of the regular endpoint-based side offsets. This is
                # the least-squares centered uniform-offset rectangle; tow
                # geometries and the original 12% planning region stay intact.
                ox0, ox1, oy0, oy1 = original
                gx0, gx1, gy0, gy1 = endpoint_guide
                side_offsets = np.array([ox0-gx0, gx1-ox1, oy0-gy0, gy1-oy1])
                margin = max(0., float(np.mean(side_offsets)))
                guide = (ox0-margin, ox1+margin, oy0-margin, oy1+margin)
                original_area = (ox1-ox0)*(oy1-oy0)
                guide_area = (guide[1]-guide[0])*(guide[3]-guide[2])
                guide_area_increase = 100.0*(guide_area/original_area-1.0)
                print("\nFIGURE 8 — EQUAL-OFFSET CENTERLINE GUIDE (display only)")
                print(f"Uniform offset on all four sides: {margin*1000:.3f} mm")
                print(f"Original plate area: {original_area*1e6:.3f} mm^2")
                print(f"Dashed guide dimensions: {(guide[1]-guide[0])*1000:.3f} × "
                      f"{(guide[3]-guide[2])*1000:.3f} mm")
                print(f"Dashed guide area: {guide_area*1e6:.3f} mm^2")
                print(f"Dashed guide area increase: {guide_area_increase:.3f}%")
                ax.plot(*xy(corners(guide)).T, color="black", linestyle="--",
                        lw=2.0, label=f"Uniform extended centerline guide (+{guide_area_increase:.2f}%)",
                        zorder=11)
            names=['Regularized_and_Master_Path','Full_Centerlines','Trimmed_Centerlines','Physical_Tows_Original','Physical_Tows_Extended','Physical_Tows_Enlarged']
            # ax.set(xlabel=labels[view][0],ylabel=labels[view][1]);ax.set_aspect('equal',adjustable='box');ax.autoscale_view();ax.grid(alpha=.2);ax.legend(fontsize=10,loc='upper left');fig.tight_layout()
            ax.set( xlabel=labels[view][0], ylabel=labels[view][1] )
            ax.set_aspect( "equal", adjustable="box" )
            ax.autoscale_view()
            ax.grid( alpha=0.2 )

            # Show legend in Figures 1–7 only
            if not show_enlarged_boundary:
                ax.legend( fontsize=9, loc="best" )

            fig.tight_layout()
            fig.savefig(out/f'{stage-1:02d}_{names[stage-2]}_{view}.png',bbox_inches='tight')
            if not SHOW_PLOTS: plt.close(fig)
    if SHOW_PLOTS: plt.show()
    plt.close('all')


def trim_curved_candidates(full, rv, b, warn_edges=True):
    """Clip imported VAT candidates to a rectangle without altering steering."""
    trimmed, source = [], {}
    for k, pp in full.items():
        intervals = clipped_intervals(pp, b)
        if len(intervals) > 1:
            raise ValueError(f"VAT tow {k} has disconnected region intersections; split path explicitly.")
        if not intervals:
            if warn_edges and tape_polygon(pp).intersection(region(b)).area > 1e-12:
                warnings.warn(f"Curved candidate {k}: tape intersects the region but centerline does not; omitted. Check coverage and support.")
            continue
        lo, hi = intervals[0]
        a, r = sample_interval(pp, rv, lo, hi)
        trimmed.append(dict(k=k, p=a, rv=r, polygon=tape_polygon(a),
                            centerline_outside_mold=False, number=len(trimmed)+1))
        source[k] = (lo, hi)
    return trimmed, source


def extend_vat_to_region(p, rv, b, transverse):
    """Continue a copy along endpoint tangents to reach the progression bounds.

    Original sample positions and attitudes are retained. Added points are
    offline extrapolation; the source reference JSON is never changed.
    """
    if not np.isfinite(VAT_MAX_AUTO_EXTENSION_M) or VAT_MAX_AUTO_EXTENSION_M <= 0:
        raise ValueError("VAT_MAX_AUTO_EXTENSION_M must be positive and finite.")
    p, rv = np.asarray(p, float).copy(), np.asarray(rv, float).copy()
    q = p[:, transverse]
    dq = np.diff(q)
    if not (np.all(dq > 1e-10) or np.all(dq < -1e-10)):
        raise ValueError("Automatic boundary extension requires monotonic VAT progression.")
    sign = 1.0 if q[-1] > q[0] else -1.0
    axis_min, axis_max = (b[2], b[3]) if transverse == 1 else (b[0], b[1])
    progress_min, progress_max = sorted((sign * axis_min, sign * axis_max))
    margin = 1e-7  # numerical allowance; clipping removes any overrun
    start_gap = max(0., sign * q[0] - progress_min)
    end_gap = max(0., progress_max - sign * q[-1])
    t0 = unit(p[1, :2] - p[0, :2])
    t1 = unit(p[-1, :2] - p[-2, :2])
    a0, a1 = sign * t0[transverse], sign * t1[transverse]
    if (start_gap > 1e-10 and a0 <= 1e-8) or (end_gap > 1e-10 and a1 <= 1e-8):
        raise ValueError("VAT endpoint tangent has insufficient progression component.")
    e0 = (start_gap + margin) / a0 if start_gap > 1e-10 else 0.
    e1 = (end_gap + margin) / a1 if end_gap > 1e-10 else 0.
    if not np.isfinite([e0, e1]).all() or max(e0, e1) > VAT_MAX_AUTO_EXTENSION_M:
        raise ValueError(f"Required tangent extension ({max(e0,e1)*1000:.3f} mm) exceeds "
                         f"VAT_MAX_AUTO_EXTENSION_M={VAT_MAX_AUTO_EXTENSION_M*1000:.3f} mm. "
                         "Check the reference, alignment and physical support.")
    parts, attitudes = [p], [rv]
    if e0 > 0.:
        parts.insert(0, np.r_[p[0, :2] - e0 * t0, p[0, 2]][None, :])
        attitudes.insert(0, rv[:1])
    if e1 > 0.:
        parts.append(np.r_[p[-1, :2] + e1 * t1, p[-1, 2]][None, :])
        attitudes.append(rv[-1:])
    report = dict(start_extension_mm=float(e0*1000), end_extension_mm=float(e1*1000),
                  start_progression_gap_mm=float(start_gap*1000),
                  end_progression_gap_mm=float(end_gap*1000),
                  original_reference_unchanged=True)
    return np.vstack(parts), np.vstack(attitudes), report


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
    auto_extension_report = dict(start_extension_mm=0., end_extension_mm=0.,
                                 start_progression_gap_mm=0., end_progression_gap_mm=0.,
                                 original_reference_unchanged=True)
    if PATH_TYPE.upper() == "VAT" and VAT_AUTO_EXTEND_TO_ENLARGED_BOUNDARY:
        p, rr, auto_extension_report = extend_vat_to_region(p, rr, b, transverse)
        e0 = auto_extension_report["start_extension_mm"]
        e1 = auto_extension_report["end_extension_mm"]
        print(f"Automatic tangent continuation: start {e0:.3f} mm, end {e1:.3f} mm (imported reference unchanged)")
        if e0 > 0. or e1 > 0.:
            warnings.warn("Added offline VAT tangent continuations outside the imported reference. "
                          "Verify steering, TCP orientation and physical tooling support before execution.")
    # All translated candidates share the same progression extent.
    # Without enough reference or continuation, no lateral shift can fill the ends.
    axis_min, axis_max = (b[2], b[3]) if transverse == 1 else (b[0], b[1])
    if p[:, transverse].min() > axis_min + 1e-8 or p[:, transverse].max() < axis_max - 1e-8:
        warnings.warn("VAT reference does not reach both design-region progression boundaries. "
                      "Check automatic boundary extension and reference alignment; do not assume full coverage.")
    kmin,kmax=shift_range(p,v,b)
    if kmax-kmin>5000: raise ValueError('Too many VAT candidates.')
    full={k:p+np.r_[k*SHIFT_DISTANCE*v,0.] for k in range(min(0,kmin-EXTRA_FULL_TOWS),max(0,kmax+EXTRA_FULL_TOWS)+1)}
    trimmed, source = trim_curved_candidates(full, rr, b)
    if not trimmed:
        raise ValueError("No VAT centerline intersects the design region.")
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
        if start == 0.0 and end == 0.0:
            pos, rot = a["p"].copy(), a["rv"].copy()
        else:
            pos,rot=sample_interval(pp,rr,lo-start,hi+end)
        final.append(dict(a,p=pos,rv=rot,polygon=tape_polygon(pos),length_before_edge_extension_mm=lengths[i]*1000,edge_target_tow=refs[i],edge_target_length_mm=targets[i]*1000,extension_start_mm=start*1000,extension_end_mm=end*1000))
    if EXTEND_EDGE_TOWS:
        for a in final:
            if a.get("edge_target_tow") is not None:
                print(f"Edge tow {a['number']:02d}: target tow {a['edge_target_tow']:02d}; "
                      f"target {a['edge_target_length_mm']:.3f} mm; "
                      f"actual {station(a['p'])[-1]*1000:.3f} mm")
    return v,full,rr,trimmed,final,auto_extension_report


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
    original = bounds()
    if not np.isfinite(MOLD_AREA_INCREASE_PERCENT) or MOLD_AREA_INCREASE_PERCENT < 0:
        raise ValueError("MOLD_AREA_INCREASE_PERCENT must be finite and nonnegative.")
    # Apply the requested allowance to VAT/CUSTOM; retain the prior ANGLE behavior.
    is_curved = PATH_TYPE.upper() in ("VAT", "CUSTOM")
    applied_area_percent = MOLD_AREA_INCREASE_PERCENT if is_curved else 0.0
    enlarged = enlarge_bounds(original, applied_area_percent) if applied_area_percent else original
    original_area = (original[1]-original[0]) * (original[3]-original[2])
    enlarged_area = (enlarged[1]-enlarged[0]) * (enlarged[3]-enlarged[2])
    print(f"Original plate: {(original[1]-original[0])*1000:.3f} × {(original[3]-original[2])*1000:.3f} mm")
    print(f"Design region: {(enlarged[1]-enlarged[0])*1000:.3f} × {(enlarged[3]-enlarged[2])*1000:.3f} mm; "
          f"area increase: {(enlarged_area/original_area-1)*100:.3f}%")
    trimmed_enlarged = None
    auto_extension_report = None
    if is_curved:
        master = reference + np.array([REFERENCE_SHIFT_X_M, REFERENCE_SHIFT_Y_M, 0.])
        v, full, ext_rv, trimmed_enlarged, final, auto_extension_report = vat_geometry(master, rv, enlarged)
        contact_count = validate_enlarged_contact(trimmed_enlarged, enlarged)
        print(f"Enlarged-boundary contact: {contact_count}/{len(trimmed_enlarged)} tow centerlines touch both boundaries.")
        if EXTRA_COVERAGE_PERCENT == 0.0:
            if EXTEND_EDGE_TOWS:
                print(f"No general longitudinal extension; only the first and last {EDGE_TOW_COUNT} edge tows are eligible for extension.")
            else:
                print("Additional longitudinal and edge-tow extensions disabled: final centerlines use the enlarged boundary.")
        # Preserve original-region paths for comparison; use the same candidate
        # centerlines and the same tow numbers as the enlarged-region output.
        trimmed, _ = trim_curved_candidates(full, ext_rv, original, warn_edges=False)
        if not trimmed:
            raise ValueError("No VAT centerline intersects the original mold region.")
        number_by_k = {a["k"]: a["number"] for a in trimmed_enlarged}
        for a in trimmed:
            a["number"] = number_by_k[a["k"]]
        for a in trimmed_enlarged + final:
            a["centerline_outside_mold"] = not bool(clipped_intervals(a["p"], original))
        auto_shift = 0.
        minimum = None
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
    out=REFERENCE_FILE.parent/OUTPUT_FOLDER_NAME
    out.mkdir(parents=True,exist_ok=True)
    dirs = {name: out/name for name in (
        "Full_Tows", "Trimmed_Original_Tows",
        "Trimmed_Enlarged_Tows", "Trimmed_Extended_Tows"
    )}
    # Only remove trajectory files generated by this script, not unrelated JSON.
    existing = []
    for name, folder in dirs.items():
        folder.mkdir(parents=True, exist_ok=True)
        pattern = "TOW_SHIFT_*.json" if name == "Full_Tows" else "TOW_*_robot_path.json"
        existing.extend(folder.glob(pattern))
    existing.extend(out.glob('05_Physical_Tows_Enlarged_*.png'))
    existing.extend(out.glob('06_Physical_Tows_Enlarged_*.png'))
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
    export_stages = [("Trimmed_Original_Tows", trimmed)]
    if trimmed_enlarged is not None:
        export_stages.append(("Trimmed_Enlarged_Tows", trimmed_enlarged))
    export_stages.append(("Trimmed_Extended_Tows", final))
    for name, items in export_stages:
        for a in items:
            filename=f"TOW_{a['number']:03d}_robot_path.json"
            export_pose(a['p'],a['rv'],frame,dirs[name]/filename)
            rows.append(dict(stage=name,tow=a['number'],shift_index=a['k'],is_master=a['k']==0,centerline_outside_mold=a['centerline_outside_mold'],length_mm=station(a['p'])[-1]*1000,points=len(a['p']),length_before_edge_extension_mm=a.get('length_before_edge_extension_mm',station(a['p'])[-1]*1000),edge_target_tow=a.get('edge_target_tow'),edge_target_length_mm=a.get('edge_target_length_mm'),extension_shortfall_mm=max(0.,a.get('edge_target_length_mm',station(a['p'])[-1]*1000)-station(a['p'])[-1]*1000),extension_each_end_mm=a.get('extension_each_end_mm',0.),extension_start_mm=a.get('extension_start_mm',a.get('extension_each_end_mm',0.)),extension_end_mm=a.get('extension_end_mm',a.get('extension_each_end_mm',0.)),file=filename))
            for x,y in a['polygon'].exterior.coords: edges.append(dict(stage=name,tow=a['number'],x_M_mm=x*1000,y_M_mm=y*1000))
    if trimmed_enlarged is not None:
        boundary_by_number = {a["number"]: a for a in trimmed_enlarged}
        for row in rows:
            if row["stage"] == "Trimmed_Enlarged_Tows":
                a = boundary_by_number[row["tow"]]
                row["start_boundary_error_mm"] = a["start_boundary_error_mm"]
                row["end_boundary_error_mm"] = a["end_boundary_error_mm"]
                row["touches_enlarged_boundary"] = a["touches_enlarged_boundary"]
    pd.DataFrame(rows).to_excel(out/'Tow_Summary.xlsx',index=False)
    pd.DataFrame(edges).to_csv(out/'Physical_Tape_Boundaries.csv',index=False)
    coverage_rows = [dict(stage="Original trimming", region="Original plate",
                          **coverage(trimmed, original))]
    if trimmed_enlarged is not None:
        coverage_rows.append(dict(stage="Enlarged trimming", region="Enlarged design region",
                                  **coverage(trimmed_enlarged, enlarged)))
    coverage_rows.append(dict(stage="Longitudinal extension", region="Original plate",
                              **coverage(final, original)))
    if trimmed_enlarged is not None:
        coverage_rows.append(dict(stage="Longitudinal extension", region="Enlarged design region",
                                  **coverage(final, enlarged)))
    stats = pd.DataFrame(coverage_rows)
    stats.to_csv(out/'Nominal_Tape_Coverage.csv',index=False)
    (out/'Tow_Generation_Settings.json').write_text(json.dumps(dict(reference_sha256=reference_digest,source_region_type=IMPORTED_GEOMETRY.get("region_type"),source_bounds_verified=IMPORTED_GEOMETRY.get("bounds_verified"),selected_entry_edge=IMPORTED_GEOMETRY.get("selected_entry_edge"),first_raw_point_xy_m=IMPORTED_GEOMETRY.get("first_raw_point_xy_m"),preferred_entry_axis=IMPORTED_GEOMETRY.get("preferred_entry_axis"),vat_design_progression_length_m=IMPORTED_FIBER_SETTINGS.get("vat_design_progression_length_m"),import_mold_geometry=IMPORT_MOLD_GEOMETRY,import_fiber_settings=IMPORT_FIBER_SETTINGS,mold_length_x_m=original[1]-original[0],mold_length_y_m=original[3]-original[2],mold_area_m2=(original[1]-original[0])*(original[3]-original[2]),path_type=PATH_TYPE,vat_shift_direction=VAT_SHIFT_DIRECTION,vat_allow_tangent_extension=VAT_ALLOW_TANGENT_EXTENSION,fiber_angle_deg=FIBER_ANGLE_DEG if PATH_TYPE.upper()=="ANGLE" else None,original_bounds_m=original,configured_mold_area_increase_percent=MOLD_AREA_INCREASE_PERCENT,require_enlarged_boundary_contact=REQUIRE_ENLARGED_BOUNDARY_CONTACT,boundary_contact_tolerance_m=BOUNDARY_CONTACT_TOLERANCE_M,enlarged_area_increase_percent=applied_area_percent,vat_auto_extend_to_enlarged_boundary=VAT_AUTO_EXTEND_TO_ENLARGED_BOUNDARY,vat_max_auto_extension_m=VAT_MAX_AUTO_EXTENSION_M,vat_automatic_tangent_extension=auto_extension_report,enlarged_bounds_m=enlarged,enlarged_area_m2=enlarged_area,enlarged_length_x_m=enlarged[1]-enlarged[0],enlarged_length_y_m=enlarged[3]-enlarged[2],auto_normal_shift_m=auto_shift,minimum_tow_count=minimum,final_tow_count=len(final),auto_align_master=AUTO_ALIGN_MASTER,auto_allow_extra_tow=AUTO_ALLOW_EXTRA_TOW,requested_tow_count=TARGET_TOW_COUNT,outside_centerline_tows=[a['number'] for a in final if a['centerline_outside_mold']],extra_coverage_percent=EXTRA_COVERAGE_PERCENT,shift_direction=v.tolist(),spacing_m=SHIFT_DISTANCE,tape_width_m=TAPE_WIDTH,reference_shift_m=[REFERENCE_SHIFT_X_M,REFERENCE_SHIFT_Y_M],R_BM=frame.tolist(),P0_B=P0_B.tolist(),extend_edge_tows=EXTEND_EDGE_TOWS,edge_tow_count=EDGE_TOW_COUNT),indent=4))
    plot_stages(out,reference,master,full,trimmed,final,original,enlarged,trimmed_enlarged)
    print(stats.to_string(index=False))
    if trimmed_enlarged is not None:
        print(f"Original tows: {len(trimmed)}; enlarged-region tows: {len(trimmed_enlarged)}; extended tows: {len(final)}; saved to {out}")
    else:
        print(f"Original tows: {len(trimmed)}; extended tows: {len(final)}; saved to {out}")
    if (stats.loc[stats.stage == "Longitudinal extension", "uncovered_percent"] > 0.001).any():
        warnings.warn("Nominal gaps remain in the original or enlarged region; check reference span, spacing and tape width.")
    print('Extended paths extend outside the original mold: offline geometry only. Verify physical support, TCP, IK, collision, timing and force before use.')
    return out


if __name__=='__main__':
    main()
