"""Paints the profile banner: the real Earth over India at this hour, finely dithered.

Day and night maps: NASA Blue Marble and Black Marble. Clouds: globe.gl. Font: Mona Sans."""
import base64, io, itertools, json, math, os, random, sys, urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np
from PIL import Image

USER = "ManasDasri"
IST = timezone(timedelta(hours=5, minutes=30))
W, H = 846, 192          # one dot is one CSS pixel
HERE = Path(__file__).parent
BOX = (32, 111, 2, 38)  # the part of the globe the camera sees: west, east, south, north
BAND = (-180, 180, 2, 38)  # clouds go all the way round, because they drift
rgb = lambda h: tuple(int(h[i:i+2], 16) for i in (1, 3, 5))
PAL = [rgb(x) for x in "#04060e #0a1430 #132c5e #1f5496 #3f8ccb #8fd0ee #eef8f8 #3d6b45 #8a8a4e #cfae72 #f08a4b #ffd98a #33265a #7d3f6e #c9627a".split()]
B = np.array([[0]])
for _ in range(3): B = np.block([[4*B, 4*B+2], [4*B+3, 4*B+1]])
BAYER = (B + .5) / 64
CAM = dict(lat=-13.0, lon=72.5, h=.50, pitch=51.5, yaw=-2.0, vfov=17.5)
unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
step = lambda a, b, x: (lambda t: t*t*(3-2*t))(np.clip((x-a)/(b-a), 0, 1))

def vec(lat, lon):
    a, o = math.radians(lat), math.radians(lon); return np.array([math.cos(a)*math.cos(o), math.cos(a)*math.sin(o), math.sin(a)])
def sun_vec(t):
    u = t.astimezone(timezone.utc); n = u.timetuple().tm_yday; b = 2*math.pi*(n-81)/364
    eot = 9.87*math.sin(2*b) - 7.53*math.cos(b) - 1.5*math.sin(b)
    return vec(-23.44*math.cos(2*math.pi*(n+10)/365), 180 - (u.hour*60+u.minute+eot)/4)
def moon_age(t): return ((t - datetime(2000, 1, 6, 18, 14, tzinfo=timezone.utc)).total_seconds()/86400) % 29.530588 / 29.530588

def camera():
    up = vec(CAM["lat"], CAM["lon"]); p = up*(1+CAM["h"]); e = unit(np.cross([0, 0, 1.], up)); n = np.cross(up, e)
    y, a = math.radians(CAM["yaw"]), math.radians(CAM["pitch"]); ahead = n*math.cos(y) + e*math.sin(y); f = ahead*math.cos(a) - up*math.sin(a)
    r = unit(np.cross(f, up)); return p, f, r, np.cross(r, f), math.tan(math.radians(CAM["vfov"]/2))
def project(lat, lon):
    p, f, r, u, k = camera(); d = vec(lat, lon) - p; z = d @ f; return (d @ r / z / k * H/2 + W/2, H/2 - d @ u / z / k * H/2)
def sample(name, mode, box, lat, lon):
    a = np.asarray(Image.open(HERE / name).convert(mode), np.float32)/255; h, w = a.shape[:2]; l, r, b, t = box
    x = (lon-l)/(r-l)*w - .5; x = x % w if box == BAND else np.clip(x, 0, w-1.001); y = np.clip((t-lat)/(t-b)*h - .5, 0, h-1.001)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int); fx, fy = x-x0, y-y0
    if a.ndim == 3: fx, fy = fx[..., None], fy[..., None]
    g = lambda i, j: a[np.minimum(y0+j, h-1), (x0+i) % w]
    return (g(0, 0)*(1-fx)+g(1, 0)*fx)*(1-fy) + (g(0, 1)*(1-fx)+g(1, 1)*fx)*fy

def render(t, S=3):
    """The scene as smooth colour, S samples per dot each way."""
    p, f, r, u, k = camera(); s = sun_vec(t); w, h = W*S, H*S
    X, Y = np.meshgrid((np.arange(w)+.5-w/2)/(h/2)*k, (h/2-np.arange(h)-.5)/(h/2)*k); d = unit(f + X[..., None]*r + Y[..., None]*u)
    b = d @ p; disc = b*b - (p @ p - 1); hit = disc > 0; dist = -b - np.sqrt(np.maximum(disc, 0)); n = unit(p + dist[..., None]*d)
    lat = np.degrees(np.arcsin(np.clip(n[..., 2], -1, 1))); lon = np.degrees(np.arctan2(n[..., 1], n[..., 0]))
    land = sample("day.jpg", "RGB", BOX, lat, lon); ndl = n @ s; ndv = np.clip(-(n*d).sum(-1), 0, 1)
    drift = t.timestamp()/3600*.6 % 360
    cl = step(.28, .85, sample("clouds.jpg", "L", BAND, lat, lon+drift)); day = step(-.06, .22, ndl); dusk = np.exp(-((ndl-.015)/.07)**2)
    grade = np.clip(land*np.array([1.25, 1.3, 1.15])+.02, 0, 1)**.82; sea = (land[..., 2] > land[..., 0]*1.25) & (land.sum(-1) < 1.0)
    grade = np.where(sea[..., None], np.array([.045, .19, .42])+land*.5, grade)
    half = unit(s - d); glint = np.where(sea, np.clip((n*half).sum(-1), 0, 1)**60, 0)*day
    lit = grade*(.25+.95*np.clip(ndl, 0, 1)**.6)[..., None]; lit = lit*(1-.85*cl[..., None]) + np.array([.95, .98, 1.])*(.35+.65*np.clip(ndl, 0, 1)**.5)[..., None]*.85*cl[..., None]
    lit = lit + glint[..., None]*np.array([1, .9, .65])*.7
    nt = sample("night.jpg", "L", BOX, lat, lon); lamp = step(.16, .62, nt)*(1-.55*cl)
    dark = np.array([.028, .06, .14]) + np.where(sea, 0, 1)[..., None]*np.array([.03, .045, .06]) + cl[..., None]*np.array([.05, .085, .16])
    dark = dark*(1-lamp[..., None]) + lamp[..., None]*np.array([1, .84, .5])*1.05
    col = lit*day[..., None] + dark*(1-day[..., None]); col += dusk[..., None]*np.array([.36, .12, .22])*(.5+.9*cl[..., None])
    rim = (1-ndv)**3.2; air = step(-.16, .2, ndl); col += rim[..., None]*(np.array([.2, .52, .85])*air[..., None]*.9 + np.array([.05, .16, .26])*(1-air[..., None]) + np.array([.85, .34, .3])*np.exp(-((ndl+.02)/.1)**2)[..., None]*.75)
    near = p + (-b)[..., None]*d; alt = np.linalg.norm(near, axis=-1)-1; m = unit(near) @ s; a2 = step(-.2, .15, m); warm = np.exp(-((m+.03)/.1)**2)
    thin, wide = np.exp(-np.maximum(alt, 0)/.006), np.exp(-np.maximum(alt, 0)/.022)
    space = np.array([.016, .024, .055]) + thin[..., None]*(np.array([.55, .88, 1.])*a2[..., None] + np.array([.1, .3, .36])*(1-a2[..., None])) + wide[..., None]*(np.array([.1, .3, .62])*a2[..., None]+np.array([.03, .07, .16])*(1-a2[..., None])) + (warm*wide)[..., None]*np.array([.8, .3, .38])*.75
    out = np.where(hit[..., None], col, space); out = np.clip(out, 0, 1).reshape(H, S, W, S, 3).mean((1, 3))
    clear = (~hit & (alt > .035)).reshape(H, S, W, S).all((1, 3))
    earthy = (hit & ~sea & (day > .12)).reshape(H, S, W, S).mean((1, 3)) > .34
    return out, clear, earthy

def dither(a, pal, land):
    a = a*255; P = np.array(pal, float); best = np.full(a.shape[:2], 1e18); out = np.zeros(a.shape[:2], int); th = np.tile(BAYER, (H//8+1, W//8+1))[:H, :W]; L = P @ [.3, .59, .11]
    for i, j in itertools.combinations(range(len(P)), 2):
        d = P[j]-P[i]; n = d @ d; q = np.clip(((a-P[i]) @ d)/n, 0, 1); e = ((a-P[i]-q[..., None]*d)**2).sum(-1) + .10*n*q*(1-q)
        if i in (7, 8, 9) or j in (7, 8, 9): e = np.where(land, e, 1e17)
        m = e < best; best[m] = e[m]; lo, hi = (i, j) if L[i] < L[j] else (j, i); q = q if hi == j else 1-q; out[m] = np.where(q > th, hi, lo)[m]
    return out

def moon(a, age, cx, cy, R=13):
    r = random.Random(4); pits = [(r.uniform(-.7, .7), r.uniform(-.7, .7), r.uniform(.12, .3)) for _ in range(9)]; ph = 2*math.pi*age
    for y in range(cy-R, cy+R+1):
        for x in range(cx-R, cx+R+1):
            X, Y = (x-cx)/R, (y-cy)/R
            if X*X+Y*Y <= 1:
                z = math.sqrt(1-X*X-Y*Y); l = max(0, X*math.sin(ph) - z*math.cos(ph)); g = .93
                for px, py, pr in pits:
                    if (X-px)**2+(Y-py)**2 < pr*pr: g -= .2
                a[y, x] = np.array([.05, .08, .16]) + np.array([.9, .95, .94])*g*min(1, l*1.25)

def png(im, k):
    f = io.BytesIO(); im.resize((im.width*k, im.height*k), 0).save(f, "PNG", optimize=True); return "data:image/png;base64," + base64.b64encode(f.getvalue()).decode()

SW, SH = 65, 27
COL = {"g": "#d9983f", "d": "#8a5426", "l": "#ffd98a", "t": "#b9c6da", "s": "#6d7f9c", "w": "#eef8f8", "m": "#c9d6e4", "k": "#3a4a68", "b": "#3f8ccb"}
def station_grid():
    """A truss, eight long solar wings, radiators and a stack of modules."""
    a = [["."]*SW for _ in range(SH)]
    def box(x, y, w, h, c):
        for j in range(y, y+h):
            for i in range(x, x+w): a[j][i] = c
    for x in (1, 9, 49, 57):  # a pair of thin blankets around a mast, above and below the truss
        for y in (0, 15):
            for k in (0, 4):
                box(x+k, y, 3, 12, "g")
                for j in range(y+2, y+12, 3): box(x+k, j, 3, 1, "d")
            box(x, y, 1, 12, "l"); box(x+3, y, 1, 12, "s")
    box(0, 12, SW, 1, "w"); box(0, 13, SW, 1, "s"); box(0, 14, SW, 1, "t")
    for i in range(1, SW, 3): a[13][i] = "t"
    for x in (20, 41):  # radiators hang below
        box(x, 15, 4, 8, "w"); box(x+1, 15, 1, 8, "m"); box(x+3, 15, 1, 8, "m")
    box(31, 3, 3, 9, "w"); box(33, 3, 1, 9, "s"); box(31, 6, 3, 1, "k"); box(30, 9, 5, 3, "m"); box(34, 9, 1, 3, "s"); box(32, 1, 1, 2, "t")
    box(25, 7, 6, 3, "w"); box(25, 9, 6, 1, "s"); box(34, 7, 6, 3, "w"); box(34, 9, 6, 1, "s"); a[8][27] = a[8][37] = "k"
    box(30, 15, 5, 4, "w"); box(34, 15, 1, 4, "s"); box(31, 19, 3, 5, "m"); box(33, 19, 1, 5, "s"); box(31, 21, 3, 1, "k"); box(32, 24, 1, 2, "t")
    box(26, 20, 5, 1, "b"); box(34, 20, 5, 1, "b"); a[16][32] = "b"
    return a

def station():
    """One bitmap rather than many shapes, so it can glide between pixels without its parts shifting."""
    im = Image.new("RGBA", (SW, SH))
    for y, row in enumerate(station_grid()):
        for x, k in enumerate(row):
            if k != ".": im.putpixel((x, y), rgb(COL[k]) + (255,))
    body = f'<g id="iss" transform="translate({-SW/2} {-SH/2})"><image width="{SW}" height="{SH}" href="{png(im, 4)}"/><rect class="nav" x="-1" y="12" width="1.5" height="1.5" fill="#ff5a4d"/><rect class="nav n2" x="{SW-.5}" y="12" width="1.5" height="1.5" fill="#7dffa0"/></g>'
    # an arc parallel to the horizon; it fades in clear of the name, as if leaving the Earth's shadow
    move = '<animateMotion path="M250 39A648 648 0 0 1 885 213" dur="64s" begin="-13s" rotate="auto" repeatCount="indefinite"/><animate attributeName="opacity" values="0;1;1" keyTimes="0;.05;1" dur="64s" begin="-13s" repeatCount="indefinite"/>'
    return f'<defs>{body}</defs><g class="fly">{move}<use href="#iss"/></g><use class="still" href="#iss" transform="translate(470 20) rotate(5)"/>'

def banner(t, active, merged):
    font = "@font-face{font-family:Mona;src:url(data:font/woff;base64," + base64.b64encode((HERE / "mona-sans.woff").read_bytes()).decode() + ")}"
    a, clear, earthy = render(t); r = random.Random(21); moon(a, moon_age(t), 742, 30); ys, xs = np.nonzero(clear); free = [(x, y) for x, y in zip(xs.tolist(), ys.tolist()) if (x-742)**2+(y-30)**2 > 20**2]
    idx = dither(a, PAL, earthy)
    for x, y in r.sample(free, min(len(free), active)): idx[y, x] = r.choice([4, 5, 5, 6])  # a faint star per active day
    im = Image.fromarray(idx.astype("uint8"), "P"); im.putpalette([v for c in PAL for v in c])
    open_sky = [(x, y) for x, y in free if not (x < 232 and 20 < y < 98) and 4 < x < W-4 and y > 3]; spots = []; o = ""
    while len(spots) < merged:
        x, y = r.choice(open_sky)
        if all(abs(x-i) > 13 or abs(y-j) > 7 for i, j in spots): spots.append((x, y))
    for i, (x, y) in enumerate(spots):  # a bright star per merged pull request
        d = f"M{x} {y-2}h1v5h-1zM{x-2} {y}h5v1h-5z" if i % 3 == 0 else f"M{x} {y-1}h1v3h-1zM{x-1} {y}h3v1h-3z"
        o += f'<path class="st" style="animation-delay:-{r.random()*6:.1f}s" d="{d}"/>'
    bx, by = (round(v) for v in project(12.97, 77.59)); tone = "#9be37a"
    ring = f'<g fill="none" stroke="{tone}"><rect x="{bx-3.5}" y="{by-3.5}" width="8" height="8" class="pg"/><rect x="{bx-6.5}" y="{by-6.5}" width="14" height="14" class="pg p2"/></g><path fill="#fff" d="M{bx-1} {by-1}h3v3h-3z"/>'
    line = f"Bengaluru, {t.strftime('%I %p').lstrip('0').lower()}"
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-label="nyxenn. {line}"><style>{font}text{{font-family:Mona,-apple-system,"Segoe UI",Helvetica,Arial,sans-serif;fill:#fff}}path,rect{{shape-rendering:crispEdges}}.st{{fill:#fff;animation:t 6s steps(1) infinite}}.n2{{animation-delay:-1s!important}}.still{{display:none}}.nav{{animation:n 2s steps(1) infinite}}.pg{{animation:p 3s steps(1) infinite}}.p2{{opacity:0;animation:q 3s steps(1) infinite}}.sh{{opacity:0;animation:s 17s steps(40) 4s infinite}}
@keyframes t{{72%{{opacity:.3}}86%{{opacity:1}}}}@keyframes n{{20%{{opacity:0}}}}@keyframes p{{66%{{opacity:0}}}}@keyframes q{{33%{{opacity:.8}}66%{{opacity:0}}}}@keyframes s{{0%{{opacity:1;transform:translate(0,0)}}4%{{opacity:0;transform:translate(90px,26px)}}to{{opacity:0;transform:translate(90px,26px)}}}}@media(prefers-reduced-motion:reduce){{*{{animation:none!important}}.fly{{display:none}}.still{{display:inline}}}}</style><clipPath id="k"><rect width="{W}" height="{H}" rx="10"/></clipPath><g clip-path="url(#k)"><image width="{W}" height="{H}" href="{png(im, 2)}"/>{o}<path class="sh" fill="#fff" d="M560 12h2v1h-2zM557 11h3v1h-3zM553 10h4v1h-4z"/>{ring}{station()}<text x="34" y="62" font-size="50" letter-spacing="-2">nyxenn</text><text x="36" y="86" font-size="14.5">{line}</text></g></svg>'''

def github(query):
    req = urllib.request.Request("https://api.github.com/graphql", json.dumps({"query": query}).encode(), {"Authorization": "Bearer " + os.environ["GITHUB_TOKEN"]})
    got = json.load(urllib.request.urlopen(req, timeout=30))
    if got.get("errors"): sys.exit(f"GitHub said no: {got['errors']}")
    return got["data"]

if __name__ == "__main__":
    t = datetime.now(IST).replace(minute=0, second=0, microsecond=0)
    noon, night = ((sun_vec(t.replace(hour=h)) @ vec(12.97, 77.59)) for h in (12, 0)); assert noon > .6 and night < -.6
    days = github('{user(login:"%s"){contributionsCollection{contributionCalendar{weeks{contributionDays{contributionCount}}}}}}' % USER)["user"]["contributionsCollection"]["contributionCalendar"]["weeks"]
    active = sum(d["contributionCount"] > 0 for w in days for d in w["contributionDays"])
    # only repos where I'm an outside contributor, not ones I own or have push access to
    merged, after = 0, ""
    while after is not None:
        got = github('{search(type:ISSUE,first:100,query:"is:pr is:merged author:%s -user:%s -user:Sprout-DevLabs"%s){pageInfo{hasNextPage endCursor}nodes{...on PullRequest{authorAssociation}}}}' % (USER, USER, after))["search"]
        merged += sum(n["authorAssociation"] == "CONTRIBUTOR" for n in got["nodes"])
        after = ',after:"%s"' % got["pageInfo"]["endCursor"] if got["pageInfo"]["hasNextPage"] else None
    Path(sys.argv[1]).write_text(banner(t, active, min(merged, 90)))
    print(f"{t:%d %b, %H:00}: {merged} merged pull requests, {active} active days")
