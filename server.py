#!/usr/bin/env python3
"""Offline Octane host for Windows. Loopback-bound, token-protected writes.

The RAW/JPEG develop engine runs in-process (engine.py: LibRaw + NumPy/OpenCV base stage, develop.wgsl on the GPU) instead of the
macOS Core Image helper; the HTTP API and the front end are unchanged."""
import argparse, copy, ctypes, hashlib, json, math, msvcrt, os, re, secrets, shutil, signal, subprocess, sys, tempfile, threading, time, uuid, webbrowser
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs, unquote
from camera_import import mounted_sources, photos_in, inside, sha256_file, copy_original
import engine, ai, camera_profiles, local_edits, film, gpu_engine
import hdr as hdr_export
# Bundled read-only resources (Octane.html, assets) live in PyInstaller's extraction dir when frozen.
ROOT = Path(getattr(sys, '_MEIPASS', Path(__file__).resolve().parent))
DEFAULT_LIBRARY = Path(os.environ.get('LOCALAPPDATA', Path.home() / 'AppData' / 'Local')) / 'Octane' / 'Library'
FOLDER_CHOOSER = None  # set by the desktop shell: callable(prompt) -> str | None
FILES_CHOOSER = None   # set by the desktop shell: callable(prompt) -> list of paths | None (Import photos…)
SAVE_CHOOSER = None    # set by the desktop shell: callable(filename, folder) -> path | None (Export → Save As…)
PICKED = {}            # token -> path of a photo chosen in the Import dialog this session (read once by /api/import)
RAW_EXT = {'.arw','.arq','.sr2','.srf','.dng','.nef','.nrw','.cr2','.cr3','.crw','.raf','.orf','.rw2','.pef','.rwl','.raw'}
IMAGE_EXT = {'.jpg','.jpeg','.jpe','.png','.tif','.tiff','.gif','.pdf'}  # JPEG, PNG, TIFF, GIF (first frame), PDF (first page)
IDENTITY_CURVE=[0,0,1,1]  # point curve as x, y pairs
CURVES=('curve','curveR','curveG','curveB','curveL')
# Numeric recipe fields: (key, low, high, default).
NUMERIC=[('exposure',-3,3,0),('contrast',-50,70,0),('saturation',-100,100,0),('temperature',-60,60,0),('hue',-180,180,0),('highlights',-100,100,0),('shadows',-100,100,0),('whites',-100,100,0),('blacks',-100,100,0),('tint',-100,100,0),('vibrance',-100,100,0),('shadowHue',0,360,0),('shadowColor',0,100,0),('highlightHue',0,360,0),('highlightColor',0,100,0),('rotation',-180,180,0),('distortion',-100,100,0),('sharpness',0,100,0),('noise',0,100,0),
    ('whitePoint',2.5,8,5),('hlRecon',0,100,100),('rangeHue',0,360,0),('rangeWidth',5,180,60),('rangeFalloff',0,100,50),('rangeHueShift',-100,100,0),('rangeSat',-100,100,0),('rangeLight',-100,100,0),
    ('skinHue',0,360,30),('skinWidth',10,120,40),('skinHueU',0,100,0),('skinSatU',0,100,0),('skinLightU',0,100,0),
    ('shadowLum',-100,100,0),('midHue',0,360,0),('midColor',0,100,0),('midLum',-100,100,0),('highlightLum',-100,100,0),('globalHue',0,360,0),('globalColor',0,100,0),('gradeBalance',-100,100,0),('gradeBlend',0,100,50),
    # Lightroom presence, detail, lens, transform, effects and calibration
    ('texture',-100,100,0),('clarity',-100,100,0),('dehaze',-100,100,0),
    ('sharpRadius',0.5,3,1),('sharpDetail',0,100,25),('sharpMasking',0,100,0),('nrDetail',0,100,50),('nrContrast',0,100,0),('colorNR',0,100,0),('colorNRDetail',0,100,50),('colorNRSmooth',0,100,50),
    ('caRed',-100,100,0),('caBlue',-100,100,0),('fringePurple',0,20,0),('fringeGreen',0,20,0),('lensVignette',-100,100,0),('lensVigMid',0,100,50),
    ('tfVertical',-100,100,0),('tfHorizontal',-100,100,0),('tfAspect',-100,100,0),('tfScale',50,150,100),('tfOffsetX',-100,100,0),('tfOffsetY',-100,100,0),
    ('vigAmount',-100,100,0),('vigMidpoint',0,100,50),('vigRoundness',-100,100,0),('vigFeather',0,100,50),('vigHighlights',0,100,0),
    ('grainAmount',0,100,0),('grainSize',0,100,25),('grainRough',0,100,50),('grainColor',0,100,0),
    # Film emulation (Creative): halation, glow, LUT intensity, negative film response
    ('halAmount',0,100,0),('halSize',0,100,30),('halThreshold',0,100,50),('halHue',0,360,10),
    ('glowAmount',0,100,0),('glowSize',0,100,40),('glowThreshold',0,100,50),('glowWarmth',-100,100,0),('lutAmount',0,100,100),('filmResponse',0,100,0),
    ('calShadowTint',-100,100,0),('calRedHue',-100,100,0),('calRedSat',-100,100,0),('calGreenHue',-100,100,0),('calGreenSat',-100,100,0),('calBlueHue',-100,100,0),('calBlueSat',-100,100,0),
    ('pcHighlights',-100,100,0),('pcLights',-100,100,0),('pcDarks',-100,100,0),('pcShadows',-100,100,0),('pcSplit1',10,40,25),('pcSplit2',35,65,50),('pcSplit3',60,90,75),
    # DaVinci Resolve-style primaries
    ('lift',-0.5,0.5,0),('gamma',-0.5,0.5,0),('gain',0,2,1),('rContrast',0,2,1),('rPivot',0,1,0.435),('midDetail',-100,100,0),('colorBoost',-100,100,0)]
DEFAULT = dict({k:d for k,_,_,d in NUMERIC},crop=None,noiseMode='manual',lensCorrection=True,bwMix=[],frame={'style':'none','size':5},
    view='auto',colorBands=[],cameraProfile='auto',lut='',lutSpace='display',stash={},masks=[],spots=[],**{k:list(IDENTITY_CURVE) for k in CURVES})
# Presets carry looks, not this photo's masks and healing spots (local_edits.LOCAL_KEYS).
PRESET_KEYS=[k for k in DEFAULT if k not in local_edits.LOCAL_KEYS]
# Lightroom's RAW defaults: capture sharpening (Amount 40, Radius 1.0, Detail 25) and colour noise reduction 25
# (Detail and Smoothness stay 50). Demosaiced sensor data is soft and has colour speckle until these are applied, so
# RAW photos start here (and Reset returns here); JPEGs, already processed in camera, start at 0.
RAW_SHARPENING={'sharpness':40,'sharpRadius':1.0,'sharpDetail':25}
RAW_COLOR_NR={'colorNR':25}
RAW_DEFAULTS={**RAW_SHARPENING,**RAW_COLOR_NR}
def initial_edit(original):
    """A new photo's settings: the defaults, plus Lightroom's RAW defaults for a camera RAW."""
    return {**DEFAULT,**(RAW_DEFAULTS if Path(original).suffix.lower() in RAW_EXT else {})}
TOKEN = secrets.token_urlsafe(32)
LOCK = threading.RLock()
CAMERA_ROOT = None  # None = scan every drive letter for a DCIM folder; a path = scan its child folders (tests)
LIB = None
CAMERA_SOURCES = {}
CAMERA_FILES = {}
DESTINATIONS = {}
EXPORTS = {}

def atomic_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False))
    temp.replace(path)

def validate_recipe(value):
    if not isinstance(value,dict): raise ValueError('Invalid adjustment recipe')
    out = copy.deepcopy(DEFAULT)
    if 'vignette' in value and 'vigAmount' not in value:
        # Older recipes: darken-only vignette 0..80 on a circular falloff.
        old=value['vignette']
        value={**value,'vigAmount':-min(100,old*1.25) if isinstance(old,(int,float)) and not isinstance(old,bool) else 0,'vigRoundness':100}
    for key, low, high, _ in NUMERIC:
        v = value.get(key,DEFAULT[key])
        if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not low <= v <= high: raise ValueError('Invalid '+key)
        out[key] = v
    view=value.get('view','auto')
    if view not in ('auto','agx','agxPunchy','standard'):raise ValueError('Invalid view transform')
    out['view']=view
    profile=value.get('cameraProfile','auto')
    if not isinstance(profile,str) or not re.fullmatch(r'[A-Za-z0-9_.-]{1,64}',profile):raise ValueError('Invalid camera profile')
    out['cameraProfile']=profile
    flag=value.get('lensCorrection',True)
    if not isinstance(flag,bool):raise ValueError('Invalid lens correction setting')
    out['lensCorrection']=flag
    noise_mode=value.get('noiseMode','manual')
    if noise_mode not in ('manual','auto'):raise ValueError('Invalid noise reduction mode')
    out['noiseMode']=noise_mode
    lut=value.get('lut','')  # LUT and mood: a LUT in the library's LUT store (film.py), or none
    if not isinstance(lut,str) or not (lut=='' or re.fullmatch(r'[0-9a-f]{16}',lut)):raise ValueError('Invalid LUT')
    out['lut']=lut
    lut_space=value.get('lutSpace','display')
    if lut_space not in film.SPACES:raise ValueError('Invalid LUT input')
    out['lutSpace']=lut_space
    for key in CURVES:
        points=value.get(key,IDENTITY_CURVE)
        if not isinstance(points,list) or any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not 0<=v<=1 for v in points):raise ValueError('Invalid curve')
        if len(points)==5:points=[v for i,y in enumerate(points) for v in (i/4,y)]  # older fixed-x curves
        xs=points[0::2]
        if not 4<=len(points)<=16 or len(points)%2 or any(b<=a for a,b in zip(xs,xs[1:])):raise ValueError('Invalid curve points')
        out[key]=list(points)
    stash=value.get('stash',{})
    if not isinstance(stash,dict) or len(stash)>40 or any(not isinstance(k,str) or not re.fullmatch(r'[A-Za-z]{1,32}',k) or not isinstance(v,dict) for k,v in stash.items()):raise ValueError('Invalid stash')
    out['stash']=stash  # values of switched-off panels, restored when switched back on (not used for rendering)
    bands=value.get('colorBands',[])
    if not isinstance(bands,list) or len(bands) not in (0,24) or any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not -100<=v<=100 for v in bands):raise ValueError('Invalid colour editor bands')
    out['colorBands']=bands
    bw=value.get('bwMix',[])
    if not isinstance(bw,list) or len(bw) not in (0,8) or any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not -100<=v<=100 for v in bw):raise ValueError('Invalid monochrome mix')
    out['bwMix']=bw
    frame=value.get('frame',{'style':'none','size':5})
    if not isinstance(frame,dict) or frame.get('style') not in ('none','white','paper','instant'):raise ValueError('Invalid frame style')
    size=frame.get('size',5)
    if isinstance(size,bool) or not isinstance(size,(int,float)) or not math.isfinite(size) or not 1<=size<=12:raise ValueError('Invalid frame size')
    out['frame']={'style':frame['style'],'size':size}
    if value.get('crop') is not None:
        c=value['crop']
        if not isinstance(c,dict): raise ValueError('Invalid crop')
        out['crop']={k:float(c[k]) for k in ('x','y','w','h')}
        c=out['crop']
        if not all(math.isfinite(v) for v in c.values()) or c['x']<0 or c['y']<0 or c['w']<.005 or c['h']<.005 or c['x']+c['w']>1.000001 or c['y']+c['h']>1.000001: raise ValueError('Invalid crop bounds')
    out['masks'],out['spots']=local_edits.validate(value)  # local adjustments and healing, in unframed photo coordinates
    return out

def geometry_header(info):
    """engine.geometry_params() for the GPU preview: how output pixels map back to the unframed photo (masks)."""
    return ','.join('%.9g'%v for v in info.get('geometry') or ())

def trash_dir():
    """Removed photos and reverted AI layers wait here while the page offers Undo; emptied at every start."""
    return LIB/'.trash'

def asset_path(ident):
    if not re.fullmatch('[a-f0-9]{32}',ident): raise ValueError('Invalid photo ID')
    p=LIB/ident
    if not (p/'meta.json').is_file(): raise ValueError('Photo not found')
    return p

class RawWorker:
    """One serial in-process lane with its own bounded decode cache (same contract as the macOS helper)."""
    def __init__(self,cache_mb=256):self.lock=threading.Lock();self.engine=engine.Engine(cache_mb)
    def close(self):self.engine.cache.clear();self.engine.full=None;self.engine.linear=None
    def request(self,payload,base=False):
        with self.lock:
            try:return self.engine.base(payload) if base else self.engine.process(payload)
            except engine.EngineError as e:raise ValueError(str(e))
            except MemoryError:raise ValueError('Not enough memory to process this photo at this size.')
    def bake(self,original,recipe,use_ai=True):
        with self.lock:
            try:return self.engine.bake_framing(original,recipe,use_ai)
            except engine.EngineError as e:raise ValueError(str(e))
            except MemoryError:raise ValueError('Not enough memory to process this photo at this size.')
FRAMING_KEYS=engine.Engine.FRAMING_KEYS
def has_framing(edit):
    return any(edit.get(k,DEFAULT[k])!=DEFAULT[k] for k in FRAMING_KEYS)

def make_crop_copy(p,meta):
    """New library photo from a photo's crop. The crop, straighten, perspective and lens corrections are baked into
    the new photo's base layer at full resolution, colour edits carry over as settings, and the original keeps its
    crop box. Returns (folder, meta) of the new photo, placed right after the original in the library order."""
    edit=validate_recipe(meta['edit'])
    if not has_framing(edit):raise ValueError('This photo has no crop or framing to make a new photo from.')
    ident=uuid.uuid4().hex;q=LIB/ident;q.mkdir()
    try:
        shutil.copy2(p/meta['original'],q/meta['original'])
        w,h=engine.write_base(q,BACKGROUND_WORKER.bake(p/meta['original'],edit))
        framing={k:copy.deepcopy(edit[k]) for k in FRAMING_KEYS}
        # Healing is baked into the new base; masks (and their AI rasters) move into the new photo's frame.
        geometry=engine.geometry_params(engine.Recipe(edit),meta.get('width') or w,meta.get('height') or h)
        masks=local_edits.reframe_rasters(local_edits.reframe_masks(edit['masks'],geometry),geometry,p,q,w/h)
        new_edit=validate_recipe({**edit,**{k:copy.deepcopy(DEFAULT[k]) for k in FRAMING_KEYS},'spots':[],'masks':masks})
        stem,ext=os.path.splitext(meta['name'])
        now=time.time()
        new={k:v for k,v in meta.items() if k not in ('thumb','ai','cropOf')}
        new.update(id=ident,name=stem+' (crop)'+ext,created=now,edit=new_edit,width=w,height=h,
            ai={'ops':(meta.get('ai') or {}).get('ops',[])+[{'op':'crop','time':now}],'width':w,'height':h,
                'originalWidth':meta.get('width'),'originalHeight':meta.get('height')},
            cropOf={'id':p.name,'name':meta['name'],'framing':framing})
        render(q/meta['original'],new_edit,q/'preview.png',1600,background=True)
        with LOCK:
            atomic_json(q/'meta.json',new)
            place_after(p.name,ident)
        return q,new
    except BaseException:
        shutil.rmtree(q,ignore_errors=True);raise

def place_after(source,ident):
    """Library order with photo `ident` right after `source` (same ordering as /api/assets: the saved order first,
    then the rest by creation). Call with LOCK held."""
    saved=json.loads((LIB/'order.json').read_text()) if (LIB/'order.json').exists() else []
    rest=sorted((r for r in LIB.glob('*/meta.json') if r.parent.name not in saved and r.parent.name!=ident),key=lambda r:json.loads(r.read_text()).get('created',0))
    order=[i for i in saved if i!=ident and (LIB/i/'meta.json').exists()]+[r.parent.name for r in rest]
    order.insert(order.index(source)+1 if source in order else len(order),ident)
    atomic_json(LIB/'order.json',order)

# Files a version shares with its source by hard link: never written in place (the original is read-only; AI layers
# are replaced atomically by engine.write_base; an AI mask raster is named by its content and never rewritten), so a
# link is safe and costs no disk space. Everything else is copied.
SHARED_FILES=(engine.AI_BASE,engine.AI_PROXY)
def shared_file(name):return name in SHARED_FILES or re.fullmatch(r'mask-[0-9a-f]{16}\.png',name) is not None
def make_version(p,meta,edit,label='crop'):
    """New library photo from the same original with its own edit (a virtual copy, like Lightroom's). Apply crop
    uses it so the source photo stays exactly as it was while the version keeps a non-destructive crop that can be
    re-cropped or undone at any time; AI tools use it so their baked pixels never land on an original. Named
    '<name> (<label>)', '(<label> 2)'..., placed right after its source."""
    edit=validate_recipe(edit)
    ident=uuid.uuid4().hex;q=LIB/ident;q.mkdir()
    try:
        for f in p.iterdir():
            if not f.is_file() or f.name=='meta.json' or f.suffix=='.tmp':continue
            if f.name==meta['original'] or shared_file(f.name):
                try:os.link(f,q/f.name)
                except OSError:shutil.copy2(f,q/f.name)  # another volume or a file system without hard links
            else:shutil.copy2(f,q/f.name)
        stem,ext=os.path.splitext(meta['name'])
        with LOCK:names={json.loads(r.read_text()).get('name') for r in LIB.glob('*/meta.json')}
        name=f'{stem} ({label}){ext}';n=2
        while name in names:name=f'{stem} ({label} {n}){ext}';n+=1
        new={k:copy.deepcopy(v) for k,v in meta.items() if k not in ('thumb','versionOf')}
        new.update(id=ident,name=name,created=time.time(),edit=edit,versionOf={'id':p.name,'name':meta['name']})
        render(q/meta['original'],edit,q/'preview.png',1600,background=True)
        with LOCK:
            atomic_json(q/'meta.json',new)
            place_after(p.name,ident)
        return q,new
    except BaseException:
        shutil.rmtree(q,ignore_errors=True);raise

# 64 GB machine: keep plenty of decoded float buffers. The background lane serves filmstrip and export work
# so the editor's preview lane stays responsive during a heavy render.
INTERACTIVE_WORKER=RawWorker(2048)
BACKGROUND_WORKER=RawWorker(512)

def render(original,recipe,output,limit,action='render',background=False,space='srgb',gray=False,frame=None,fine=None,hdr=None):
    worker=BACKGROUND_WORKER if background else INTERACTIVE_WORKER
    return worker.request(dict(input=str(original),output=str(output),recipe=recipe,limit=limit,action=action,space=space,gray=gray,frame=frame,fine=fine,hdr=hdr))

class Handler(BaseHTTPRequestHandler):
    server_version='OctaneLocal/2'
    def log_message(self,*args): pass
    def send(self,body,status=200,kind='application/json',extra=None):
        if isinstance(body,(dict,list)): body=json.dumps(body).encode()
        if isinstance(body,str): body=body.encode()
        self.send_response(status); self.send_header('Content-Type',kind); self.send_header('Content-Length',str(len(body))); self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');self.send_header('Referrer-Policy','no-referrer');self.send_header('X-Frame-Options','DENY')
        self.send_header('Content-Security-Policy',"default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' blob: data:; connect-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        for k,v in (extra or {}).items():self.send_header(k,v)
        self.end_headers()
        try:self.wfile.write(body)
        except (BrokenPipeError,ConnectionResetError):pass
    def send_file(self,path,filename):
        self.send_response(200)
        self.send_header('Content-Type',{'.heic':'image/heic','.jpg':'image/jpeg','.avif':'image/avif','.jxl':'image/jxl'}.get(path.suffix,'image/png'))
        self.send_header('Content-Length',str(path.stat().st_size))
        self.send_header('Content-Disposition',f'attachment; filename="{filename}"')
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.end_headers()
        try:
            with path.open('rb') as source:
                shutil.copyfileobj(source,self.wfile,1024*1024)
        except (BrokenPipeError,ConnectionResetError):pass
    def permitted(self,write=False):
        if self.headers.get('Host') != f'127.0.0.1:{self.server.server_port}': self.send({'error':'Invalid host'},403);return False
        origin=self.headers.get('Origin')
        if origin and origin!=f'http://127.0.0.1:{self.server.server_port}': self.send({'error':'Foreign origin denied'},403);return False
        if write and not secrets.compare_digest(self.headers.get('X-Octane-Token',''),TOKEN):self.send({'error':'Session token required. Reload Octane.'},403);return False
        return True
    def read_json(self):
        n=int(self.headers.get('Content-Length','0'))
        if n<1 or n>200000:raise ValueError('Invalid request size')
        return json.loads(self.rfile.read(n))
    def camera_sources(self):
        sources=mounted_sources(CAMERA_ROOT)
        with LOCK:CAMERA_SOURCES.update({item['id']:item for item in sources})
        return [{'id':item['id'],'name':item['name']} for item in sources]
    def camera_files(self,source_id):
        source=next((item for item in mounted_sources(CAMERA_ROOT) if item['id']==source_id),None)
        if not source:raise ValueError('Camera card is no longer mounted.')
        photos,limited=photos_in(source)
        with LOCK:
            for item in photos:CAMERA_FILES[item['id']]={**item,'source_id':source_id,'root':source['root']}
        return {'files':[{k:item[k] for k in ('id','name','relative','format','size')} for item in photos],
                'limited':limited}
    def do_GET(self):
        if not self.permitted():return
        parsed=urlparse(self.path);path=parsed.path
        try:
            if path=='/favicon.ico':return self.send(b'',status=204,kind='image/x-icon')
            if path=='/develop.wgsl':return self.send((ROOT/'develop.wgsl').read_bytes(),kind='text/plain; charset=utf-8')
            if path=='/api/gpu':
                try:return self.send({'ok':True,**engine.GPU.warm_up()})
                except Exception as e:return self.send({'ok':False,'error':str(e)})
            if path in ('/','/Octane.html'):
                page=(ROOT/'Octane.html').read_text(encoding='utf-8')
                fragments=''.join((ROOT/name).read_text(encoding='utf-8') for name in ('ai-ui.html','app-ui.html','gpu-preview.html','pro-ui.html','profile-ui.html','mask-ui.html') if (ROOT/name).is_file())
                if fragments and '</html>' in page:i=page.rindex('</html>');page=page[:i]+fragments+page[i:]
                return self.send(page,kind='text/html; charset=utf-8')
            if path=='/api/session':return self.send({'token':TOKEN,'app':'Octane RAW','version':3,'local':True})
            ticket=re.fullmatch('/api/export/([A-Za-z0-9_-]{43})',path)
            if ticket:
                with LOCK:item=EXPORTS.pop(ticket[1],None)
                if not item or item[2]<time.time():raise ValueError('Export expired. Please try again.')
                output,folder,_,filename=item
                try:return self.send_file(output,filename)
                finally:shutil.rmtree(folder,ignore_errors=True)
            if path=='/api/ai/status':return self.send(ai.status())
            if path=='/api/ai/job':
                job=ai.get_job(parse_qs(parsed.query).get('id',[''])[0])
                if not job:raise ValueError('Unknown task')
                return self.send(job)
            if path=='/api/camera/sources':return self.send(self.camera_sources())
            if path=='/api/camera/files':return self.send(self.camera_files(parse_qs(parsed.query).get('source',[''])[0]))
            if path.startswith('/api/profiles'):return self.profiles_get(parsed)
            if path=='/api/luts':return self.send(film.STORE.all())
            m=re.fullmatch('/api/luts/([0-9a-f]{16})',path)
            if m:
                # A LUT for the GPU preview: the lutData rows of develop.wgsl (float32).
                lut=film.STORE.read(m[1])
                if lut is None:return self.send({'error':'LUT not found'},404)
                return self.send(gpu_engine.pack_lut(lut).tobytes(),kind='application/octet-stream')
            if path=='/api/presets':return self.presets_get()
            if path=='/api/assets':
                with LOCK: records=[json.loads(p.read_text()) for p in LIB.glob('*/meta.json')]
                for record in records:record['edit']=validate_recipe(record.get('edit',{}))
                order=json.loads((LIB/'order.json').read_text()) if (LIB/'order.json').exists() else []
                rank={v:i for i,v in enumerate(order)}
                return self.send(sorted(records,key=lambda r:(rank.get(r['id'],len(order)),r['created'])))
            thumb=re.fullmatch('/api/assets/([a-f0-9]{32})/thumb',path)
            if thumb:
                p=asset_path(thumb[1]);small=p/'preview.thumb.jpg'
                return self.send(small.read_bytes() if small.exists() else (p/'preview.png').read_bytes(),kind='image/jpeg' if small.exists() else 'image/png')
            m=re.fullmatch('/api/assets/([a-f0-9]{32})/preview',path)
            if m:
                p=asset_path(m[1])/'preview.png';return self.send(p.read_bytes(),kind='image/png')
            m=re.fullmatch('/api/assets/([a-f0-9]{32})/mask/([0-9a-f]{16})',path)
            if m:
                # An AI mask raster for the GPU preview: 8-bit coverage of the unframed photo, row-major.
                a=local_edits.read_raster(asset_path(m[1]),m[2])
                if a is None:return self.send({'error':'AI mask not found'},404)
                return self.send(a.tobytes(),kind='application/octet-stream',extra={'X-Octane-Width':str(a.shape[1]),'X-Octane-Height':str(a.shape[0])})
            return self.send({'error':'Not found'},404)
        except (ValueError,OSError) as e:self.send({'error':str(e)},400)
    def do_POST(self):
        if not self.permitted(True):return
        parsed=urlparse(self.path)
        try:
            if parsed.path=='/api/import':return self.import_raw(parsed)
            if parsed.path=='/api/import/pick':return self.pick_import_files()
            if parsed.path=='/api/reveal':return self.reveal_original()
            if parsed.path=='/api/export/folder':return self.export_folder_post()
            if parsed.path=='/api/export/save':return self.save_export(parsed)
            if parsed.path=='/api/ui/message':return self.ui_message()
            restore=re.fullmatch('/api/assets/([a-f0-9]{32})/restore',parsed.path)
            if restore:return self.restore_photo(restore[1])
            if parsed.path=='/api/trash/empty':return self.empty_trash()
            if parsed.path.startswith('/api/ai/'):return self.ai_post(parsed)
            if parsed.path.startswith('/api/profiles/'):return self.profiles_post(parsed)
            if parsed.path=='/api/luts':return self.import_lut(parsed)
            if parsed.path.startswith('/api/output/'):return self.output_post(parsed)
            if parsed.path.startswith('/api/presets/'):return self.presets_post(parsed)
            if parsed.path=='/api/camera/destination':return self.choose_camera_destination()
            if parsed.path=='/api/camera/import':return self.import_camera_file()
            if parsed.path in ('/api/info','/api/auto'):
                req=self.read_json();p=asset_path(req['id']);meta=json.loads((p/'meta.json').read_text())
                result=INTERACTIVE_WORKER.request(dict(input=str(p/meta['original']),recipe=validate_recipe(req.get('edit',meta['edit'])),action='inspect' if parsed.path=='/api/info' else 'auto',limit=384))
                if parsed.path=='/api/info':
                    with LOCK:
                        meta=json.loads((p/'meta.json').read_text());meta.update(result);atomic_json(p/'meta.json',meta)
                return self.send(result)
            if parsed.path=='/api/order':
                ids=self.read_json().get('ids')
                if not isinstance(ids,list) or len(ids)>10000 or any(not isinstance(v,str) or not re.fullmatch('[a-f0-9]{32}',v) for v in ids):raise ValueError('Invalid order')
                with LOCK:atomic_json(LIB/'order.json',ids)
                return self.send({'saved':True})
            m=re.fullmatch('/api/assets/([a-f0-9]{32})/crop-copy',parsed.path)
            if m:
                p=asset_path(m[1]);self.read_json()
                meta=json.loads((p/'meta.json').read_text())
                _,new=make_crop_copy(p,meta)
                return self.send(new)
            m=re.fullmatch('/api/assets/([a-f0-9]{32})/version',parsed.path)
            if m:
                p=asset_path(m[1]);req=self.read_json()
                if not isinstance(req.get('edit'),dict):raise ValueError('Missing edit')
                meta=json.loads((p/'meta.json').read_text())
                _,new=make_version(p,meta,req['edit'],'copy' if req.get('label')=='copy' else 'crop')  # Ctrl+' / Apply crop
                return self.send(new)
            if parsed.path=='/api/export/prepare':
                req=self.read_json();p=asset_path(req['id']);recipe=validate_recipe(req.get('edit',{}))
                meta=json.loads((p/'meta.json').read_text())
                format=req.get('format','png')
                if format not in ('png','compactHEIF','jpeg','webJpeg','fineColor','fineGray','instagram','ultraHdr','hdrAvif','hdrJxl'):raise ValueError('Invalid export format')
                space=req.get('space','srgb')
                if space not in ('srgb','p3'):raise ValueError('Invalid export colour space')
                if format in ('jpeg','webJpeg','fineColor','fineGray','instagram'):space='srgb'  # the JPEG exports are plain sRGB
                gray=req.get('gray') is True and format=='png'  # untoned B&W -> one-channel grayscale PNG (mono.py)
                # HDR (hdr.py): Ultra HDR JPEG (SDR base in the chosen space + gain map), or the HDR rendition in BT.2020 PQ
                # as AVIF / JPEG XL (developed in Display P3 on the way, so P3 colours survive). headroom: stops above SDR white.
                hdr=None
                if format in ('ultraHdr','hdrAvif','hdrJxl'):
                    headroom=req.get('headroom',3)
                    if isinstance(headroom,bool) or headroom not in hdr_export.STOPS:raise ValueError('Invalid HDR headroom')
                    hdr={'kind':{'ultraHdr':'ultrahdr','hdrAvif':'avif','hdrJxl':'jxl'}[format],'stops':float(headroom)}
                    if format!='ultraHdr':space='p3'
                # Every single-photo format can carry the photo's own decorative frame (Frame section) or none.
                frame=recipe.get('frame') if req.get('frame') is True and (recipe.get('frame') or {}).get('style') in ('white','paper','instant') else None
                extension={'compactHEIF':'heic','jpeg':'jpg','webJpeg':'jpg','fineColor':'jpg','fineGray':'jpg','instagram':'jpg','ultraHdr':'jpg','hdrAvif':'avif','hdrJxl':'jxl'}.get(format,'png')
                # webJpeg: 3000 px on the long edge (frame included), the highest JPEG quality that fits in 4 MB.
                # fineColor / fineGray: full-resolution JPEG at the perceptual sweet spot (colour q92 4:4:4, B&W one grey channel q90).
                size,action={'webJpeg':(3000,'jpegCapped'),'fineColor':(0,'jpegFine'),'fineGray':(0,'jpegFine')}.get(format,(0,{'compactHEIF':'compactHEIF','jpeg':'jpeg'}.get(format,'hdr' if hdr else 'render')))
                if format=='instagram':
                    # Instagram: sRGB-tagged q92 JPEG exactly 1080 px wide (frame included). The base is developed at the
                    # long edge that makes the cropped photo about 1080 px wide; the engine resizes to exactly 1080.
                    c=recipe.get('crop') or {'w':1,'h':1};w=(meta.get('width') or 1)*c['w'];h=(meta.get('height') or 1)*c['h']
                    size,action=math.ceil(engine.INSTAGRAM_WIDTH*max(w,h)/w),'jpegInstagram'
                filename=req.get('filename','Turbo-photo.'+extension)
                if not isinstance(filename,str) or not re.fullmatch(r'[A-Za-z0-9._-]{1,150}\.'+extension,filename):
                    raise ValueError('Invalid export filename')
                folder=Path(tempfile.mkdtemp(prefix='octane-export-'))
                try:
                    output=folder/('photo.'+extension)
                    result=render(p/meta['original'],recipe,output,size,action=action,background=True,space=space,gray=gray,frame=frame,fine={'fineGray':'gray','fineColor':'color'}.get(format),hdr=hdr)
                    ticket=secrets.token_urlsafe(32)
                    with LOCK:
                        expired=[key for key,item in EXPORTS.items() if item[2]<time.time()]
                        for key in expired:
                            shutil.rmtree(EXPORTS.pop(key)[1],ignore_errors=True)
                        EXPORTS[ticket]=(output,folder,time.time()+300,filename)
                    return self.send({'url':'/api/export/'+ticket,'bytes':output.stat().st_size,'grayscale':bool(result.get('grayscale')),'quality':result.get('jpegQuality'),'width':result.get('outputWidth'),'height':result.get('outputHeight'),'toningDropped':bool(result.get('toningDropped')),'hdr':result.get('hdr'),'headroom':result.get('headroom')})
                except BaseException:
                    shutil.rmtree(folder,ignore_errors=True)
                    raise
            if parsed.path=='/api/base':
                # Scene-referred float16 base for the editor's WebGPU develop pass (develop.wgsl).
                req=self.read_json();p=asset_path(req['id']);recipe=validate_recipe(req.get('edit',{}))
                limit=req.get('maxPixels',1600);region=req.get('region')
                meta=json.loads((p/'meta.json').read_text())
                if region is not None:
                    # Zoomed editor: a native-resolution part of the photo (fractions of the framed photo).
                    if not (isinstance(region,list) and len(region)==4 and all(isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) for v in region)
                            and 0<=region[0]<region[2]<=1 and 0<=region[1]<region[3]<=1):raise ValueError('Invalid preview region')
                    if isinstance(limit,bool) or not isinstance(limit,int) or not 256<=limit<=4096:raise ValueError('Invalid preview size')
                    tile,info=INTERACTIVE_WORKER.request(dict(input=str(p/meta['original']),recipe=recipe,limit=limit,region=region),base=True)
                    return self.send(tile.tobytes(),kind='application/octet-stream',extra={'X-Octane-Width':str(info['tileWidth']),'X-Octane-Height':str(info['tileHeight']),
                        'X-Octane-Margin':str(info['margin']),'X-Octane-Full':'%.6f,%.6f'%(info['fullWidth'],info['fullHeight']),'X-Octane-Offset':'%.6f,%.6f'%tuple(info['offset']),
                        'X-Octane-Rect':','.join('%.8f'%v for v in info['rect']),'X-Octane-Source':'%d,%d'%(info['sourceWidth'],info['sourceHeight']),
                        'X-Octane-Format':info.get('format','RAW'),'X-Octane-Render-MS':str(info['renderMS']),'X-Octane-Cache-Hit':str(info['cacheHit']).lower(),
                        'X-Octane-Channels':'8','X-Octane-Airlight':','.join('%.6g'%v for v in info.get('airlight',(0,0,0))),'X-Octane-Base-Scale':'%.6g'%info['baseScale'],'X-Octane-Geometry':geometry_header(info)})
                if isinstance(limit,bool) or limit not in (768,960,1200,1600,2048,2400):raise ValueError('Invalid preview size')
                pixels,info=INTERACTIVE_WORKER.request(dict(input=str(p/meta['original']),recipe=recipe,limit=limit),base=True)
                return self.send(pixels.tobytes(),kind='application/octet-stream',extra={'X-Octane-Width':str(pixels.shape[1]),'X-Octane-Height':str(pixels.shape[0]),
                    'X-Octane-Format':info.get('format','RAW'),'X-Octane-Render-MS':str(info.get('renderMS',0)),'X-Octane-Cache-Hit':str(info.get('cacheHit',False)).lower(),
                    'X-Octane-Channels':'8','X-Octane-Airlight':','.join('%.6g'%v for v in info.get('airlight',(0,0,0))),'X-Octane-Base-Scale':'%.6g'%info.get('baseScale',1),'X-Octane-Geometry':geometry_header(info)})
            if parsed.path=='/api/render':
                req=self.read_json();p=asset_path(req['id']);recipe=validate_recipe(req.get('edit',{}));mode=req.get('mode','preview')
                if mode not in ('draft','preview','export','film','fullPreview'):raise ValueError('Invalid render mode')
                meta=json.loads((p/'meta.json').read_text());limit={'draft':800,'preview':1600,'export':0,'film':2048,'fullPreview':0}[mode]
                requested=req.get('maxPixels')
                if requested is not None:
                    allowed={'draft':{768,960,1024},'preview':{768,960,1200,1600}}
                    if mode not in allowed or isinstance(requested,bool) or not isinstance(requested,int) or requested not in allowed[mode]:raise ValueError('Invalid preview size')
                    limit=requested
                with tempfile.TemporaryDirectory(prefix='octane-output-') as temp:
                    is_jpeg=mode in ('fullPreview')
                    out=Path(temp)/('image.jpg' if is_jpeg else 'image.png');info=render(p/meta['original'],recipe,out,limit,'jpeg' if is_jpeg else 'preview' if mode=='preview' else 'render',background=mode in ('export','film'));body=out.read_bytes()
                    if mode=='preview' and req.get('cache',False):
                        with LOCK:
                            current=json.loads((p/'meta.json').read_text())
                            if validate_recipe(current['edit'])==recipe:
                                (p/'preview.tmp').write_bytes(body);(p/'preview.tmp').replace(p/'preview.png')
                                thumb=out.with_suffix('.thumb.jpg')
                                if thumb.exists():shutil.copyfile(thumb,p/'preview.thumb.jpg')
                    return self.send(body,kind='image/jpeg' if is_jpeg else 'image/png',extra={'X-Octane-Render-MS':str(info.get('renderMS',0)),'X-Octane-Cache-Hit':str(info.get('cacheHit',False)).lower(),'X-Octane-Render-Limit':str(limit)})
            m=re.fullmatch('/api/assets/([a-f0-9]{32})',parsed.path)
            if m:
                p=asset_path(m[1]);req=self.read_json()
                with LOCK:
                    meta=json.loads((p/'meta.json').read_text());meta['edit']=validate_recipe(req['edit']);atomic_json(p/'meta.json',meta)
                return self.send({'saved':True})
            return self.send({'error':'Not found'},404)
        except subprocess.TimeoutExpired:self.send({'error':'RAW processing timed out; the original is unchanged.'},422)
        except (ValueError,KeyError,OSError,TimeoutError) as e:self.send({'error':str(e)},422)
    # Camera profiles (camera_profiles.py): list, ColorChecker fit, save, body default, delete.
    def profiles_get(self,parsed):
        store=camera_profiles.STORE;m=re.fullmatch('/api/profiles/([a-f0-9]{32})',parsed.path)
        if m:
            profile=store.get(m[1])
            if not profile:raise ValueError('Profile not found')
            return self.send(profile)
        if parsed.path!='/api/profiles':return self.send({'error':'Not found'},404)
        query=parse_qs(parsed.query);p=asset_path(query.get('photo',[''])[0]);meta=json.loads((p/'meta.json').read_text())
        info={'camera':meta.get('camera'),'raw':meta.get('format','RAW')=='RAW','ai':bool(meta.get('ai'))}
        choice=validate_recipe({'cameraProfile':query.get('choice',[meta['edit'].get('cameraProfile','auto')])[0]})['cameraProfile']  # the editor's unsaved choice
        if info['raw']:  # metadata only (own LibRaw handle, no decode cache), so it never waits for a preview decode
            try:info.update(INTERACTIVE_WORKER.engine.profile_info(p/meta['original'],choice))
            except engine.EngineError as e:info['error']=str(e)
        camera=info.get('camera')
        return self.send({**info,'profiles':[camera_profiles.summary(x) for x in store.all(camera)],'default':store.defaults().get(camera)})
    def profiles_post(self,parsed):
        store=camera_profiles.STORE;action=parsed.path[len('/api/profiles/'):];req=self.read_json()
        try:
            if action=='build':
                p=asset_path(req.get('id',''));meta=json.loads((p/'meta.json').read_text())
                corners=req.get('corners')
                if not isinstance(corners,list) or len(corners)!=4 or any(not isinstance(c,list) or len(c)!=2 or any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not -.05<=v<=1.05 for v in c) for c in corners):raise ValueError('Invalid chart corners')
                with INTERACTIVE_WORKER.lock:
                    try:fit=INTERACTIVE_WORKER.engine.fit_chart(dict(input=str(p/meta['original']),recipe=validate_recipe(req.get('edit',meta['edit'])),corners=corners,hueSat=bool(req.get('hueSat',True))))
                    except engine.EngineError as e:raise ValueError(str(e))
                draft=store.add_draft({**fit,'shot':meta['name']})
                return self.send({**fit,'draft':draft})
            if action=='save':
                target=req.get('target','new')
                profile=store.save_draft(req.get('draft'),req.get('name'),target if target=='new' else str(target))
                if req.get('setDefault'):store.set_default(profile['camera'],profile['id'])
                return self.send({'profile':camera_profiles.summary(profile),'default':store.defaults().get(profile['camera'])})
            if action=='default':
                camera=req.get('camera');defaults=store.set_default(camera,req.get('profile'))
                return self.send({'default':defaults.get(camera)})
            return self.send({'error':'Not found'},404)
        except camera_profiles.ProfileError as e:raise ValueError(str(e))
    def delete_profile(self,ident):
        """Delete a profile; photos that used it go back to their body default."""
        try:profile=camera_profiles.STORE.delete(ident)
        except camera_profiles.ProfileError as e:raise ValueError(str(e))
        reset=0
        with LOCK:
            for record in LIB.glob('*/meta.json'):
                meta=json.loads(record.read_text())
                if (meta.get('edit') or {}).get('cameraProfile')==ident:meta['edit']['cameraProfile']='auto';atomic_json(record,meta);reset+=1
        return self.send({'removed':True,'name':profile['name'],'photosReset':reset})
    # Output check (display_color.py) and AI suggestions (advisor.py: local Ollama, or the user's Codex CLI in the
    # cloud): how the current edit will hold up on other people's screens. Cloud advice needs an explicit allowCloud.
    def output_post(self,parsed):
        import display_color, advisor
        action=parsed.path[len('/api/output/'):];req=self.read_json()
        if action=='providers':return self.send(advisor.providers())
        if action not in ('check','advice'):return self.send({'error':'Not found'},404)
        p=asset_path(req.get('id',''));meta=json.loads((p/'meta.json').read_text())
        provider=req.get('provider','local')
        if action=='advice' and provider not in ('local','cloud'):raise ValueError('Unknown suggestion provider')
        if action=='advice' and provider=='cloud' and req.get('allowCloud') is not True:raise ValueError('Cloud suggestions are off. Turn them on under File > Output Check.')
        recipe=validate_recipe(req.get('edit',meta['edit']))
        with tempfile.TemporaryDirectory(prefix='octane-check-') as temp:
            out=Path(temp)/'check.jpg'
            render(p/meta['original'],recipe,out,1024,action='jpeg',background=True)
            report=display_color.check_file(out)
            if action=='advice':
                model=req.get('model') if isinstance(req.get('model'),str) else None
                try:report['advice']=advisor.suggest(out,recipe,report,{k:(lo,hi) for k,lo,hi,_ in NUMERIC},provider,model)
                except advisor.AdvisorError as e:raise ValueError(str(e))
        return self.send(report)
    # User presets (presets.py): named groups of recipe values in <library>/presets, applied by the editor.
    def preset_store(self):
        import presets
        return presets.STORE if presets.STORE and presets.STORE.root==LIB/'presets' else presets.open_store(LIB/'presets')
    def presets_get(self):
        import presets
        return self.send({'presets':self.preset_store().all(),'groups':presets.groups(PRESET_KEYS)})
    def presets_post(self,parsed):
        import presets
        action=parsed.path[len('/api/presets/'):];req=self.read_json();store=self.preset_store()
        try:
            if action=='save':
                camera=None
                if req.get('photo'):
                    camera=json.loads((asset_path(req['photo'])/'meta.json').read_text()).get('camera')
                preset=store.save(req.get('name'),req.get('groups'),validate_recipe(req.get('edit',{})),PRESET_KEYS,camera,req.get('id'))
                return self.send(preset)
            if action=='rename':return self.send(store.rename(req.get('id'),req.get('name')))
            return self.send({'error':'Not found'},404)
        except presets.PresetError as e:raise ValueError(str(e))
    def delete_preset(self,ident):
        import presets
        try:preset=self.preset_store().delete(ident)
        except presets.PresetError as e:raise ValueError(str(e))
        return self.send({'removed':True,'name':preset['name']})
    def ui_message(self):
        """Real Windows message box (confirm / alert) so the app never uses browser-style pop-ups."""
        req=self.read_json();kind=req.get('kind');text=str(req.get('text',''))[:3000];title=str(req.get('title','Octane'))[:120]
        if kind not in ('confirm','alert'):raise ValueError('Invalid dialog')
        user32=ctypes.windll.user32;owner=user32.FindWindowW(None,'Octane') or 0
        if kind=='confirm':flags=0x04|(0x30 if req.get('danger') else 0x20)|0x100  # Yes/No, warning/question, default No
        else:flags=0x00|{'error':0x10,'warn':0x30}.get(req.get('level'),0x40)       # OK + icon
        result=user32.MessageBoxW(owner,text,title,flags|0x10000)                   # MB_SETFOREGROUND
        return self.send({'ok':result in (1,6)})
    def ai_post(self,parsed):
        action=parsed.path[len('/api/ai/'):];query={k:v[0] for k,v in parse_qs(parsed.query).items()}
        try:
            if action=='install':
                body=self.read_json()
                if 'runtime' in body:  # optional GPU engine (NVIDIA TensorRT for RTX)
                    rid=body['runtime']
                    if rid not in ai.RUNTIMES:raise ValueError('Unknown runtime')
                    job=ai.start_job('install','Setting up '+ai.RUNTIMES[rid]['title'],lambda j:ai.install_runtime(rid,j))
                    return self.send(job.public())
                ids=body.get('models') or list(ai.STANDARD_MODELS)  # optional models install only on request
                if not isinstance(ids,list) or any(m not in ai.MODELS for m in ids):raise ValueError('Unknown model')
                job=ai.start_job('install','Setting up AI models',lambda j:ai.install_models(ids,j))
                return self.send(job.public())
            if action=='settings':
                device=self.read_json().get('device')
                if device not in ('auto','cpu'):raise ValueError('Invalid device')
                ai.save_settings(device=device);return self.send(ai.status())
            if action=='recalibrate':
                job=ai.start_job('calibrate','Detecting the fastest processor',lambda j:(ai.calibrate(j),ai.status())[1])
                return self.send(job.public())
            if action=='cancel':
                return self.send({'cancelled':ai.cancel_job(self.read_json().get('id',''))})
            if action=='mask':
                # AI subject / sky / person selection: a raster of the unframed photo (healing and AI layers
                # included), stored beside the original as mask-<ref>.png for a mask component to point at.
                body=self.read_json();p=asset_path(body.get('id',''));kind=body.get('kind')
                if kind not in ai.MASK_MODELS:raise ValueError('Unknown AI mask')
                model=ai.MASK_MODELS[kind]
                if not ai.is_installed(model):raise ai.AiError(ai.MODELS[model]['name']+' is not installed.')
                meta=json.loads((p/'meta.json').read_text());recipe=validate_recipe(body.get('edit',meta['edit']))
                unframed=engine.Recipe({**recipe,**{k:copy.deepcopy(DEFAULT[k]) for k in FRAMING_KEYS}})
                def work(job):
                    job.message='Preparing image…'
                    with INTERACTIVE_WORKER.lock:
                        img,info,_=INTERACTIVE_WORKER.engine._base(p/meta['original'],unframed,ai.MASK_EDGE,'render')
                    a=ai.segment(img,kind,recipe['exposure'],job)
                    job.message='Saving mask…'
                    ref=local_edits.save_raster(p,a)
                    return {'id':p.name,'kind':kind,'ref':ref,'width':int(a.shape[1]),'height':int(a.shape[0]),'coverage':round(float(a.mean())/255,4)}
                return self.send(ai.start_job('mask','Finding the '+kind,work).public())
            if action=='remove-model':
                model=self.read_json().get('model')
                if model in ai.RUNTIMES:
                    with ai._busy:ai.remove_runtime(model)
                    return self.send(ai.status())
                if model not in ai.MODELS:raise ValueError('Unknown model')
                with ai._busy:
                    ai._sessions.clear()
                    ai.remove_model(model)
                return self.send(ai.status())
            if action=='revert':
                p=asset_path(self.read_json()['id'])
                meta=json.loads((p/'meta.json').read_text())
                # Undo: the AI layer and the photo's size wait in the library's trash; /api/ai/unrevert puts them back.
                token=uuid.uuid4().hex;stash=trash_dir()/f'revert-{p.name}-{token}';stash.mkdir(parents=True)
                with LOCK:
                    for name in (engine.AI_BASE,engine.AI_PROXY):
                        if (p/name).exists():os.replace(p/name,stash/name)
                atomic_json(stash/'meta.json',{k:meta[k] for k in ('ai','width','height') if k in meta})
                try:
                    if meta.get('cropOf'):
                        # A photo made from a crop keeps its crop: rebuild that base from the original decode.
                        crop=meta['cropOf']
                        w,h=engine.write_base(p,BACKGROUND_WORKER.bake(p/meta['original'],{**meta['edit'],**crop['framing']},use_ai=False))
                        with LOCK:
                            meta=json.loads((p/'meta.json').read_text())
                            meta['ai']={'ops':[{'op':'crop','time':time.time()}],'width':w,'height':h,'originalWidth':(meta.get('ai') or {}).get('originalWidth',w),'originalHeight':(meta.get('ai') or {}).get('originalHeight',h)}
                            meta['width'],meta['height']=w,h
                            atomic_json(p/'meta.json',meta)
                    else:
                        with LOCK:
                            meta=json.loads((p/'meta.json').read_text());info=meta.pop('ai',None)
                            engine.clear_base(p)
                            if info:meta['width'],meta['height']=info['originalWidth'],info['originalHeight']
                            atomic_json(p/'meta.json',meta)
                except BaseException:
                    with LOCK:
                        for name in (engine.AI_BASE,engine.AI_PROXY):
                            if (stash/name).exists():os.replace(stash/name,p/name)
                    shutil.rmtree(stash,ignore_errors=True);raise
                self.refresh_preview(p,meta);return self.send({**meta,'undo':token})
            if action=='unrevert':
                req=self.read_json();p=asset_path(str(req.get('id','')));token=str(req.get('undo',''))
                stash=trash_dir()/f'revert-{p.name}-{token}'
                if not re.fullmatch('[a-f0-9]{32}',token) or not (stash/'meta.json').is_file():raise ValueError('That revert can no longer be undone.')
                saved=json.loads((stash/'meta.json').read_text())
                with LOCK:
                    for name in (engine.AI_BASE,engine.AI_PROXY):   # a crop's rebuilt base goes; the old layer comes back
                        if (stash/name).exists():os.replace(stash/name,p/name)
                        else:(p/name).unlink(missing_ok=True)
                    meta=json.loads((p/'meta.json').read_text());meta.pop('ai',None);meta.update(saved)
                    atomic_json(p/'meta.json',meta)
                shutil.rmtree(stash,ignore_errors=True)
                self.refresh_preview(p,meta);return self.send(meta)
            if action=='run':
                p=asset_path(query.get('id',''));op=query.get('op','')
                if op not in ('denoise','detail','enlarge','remove','deblur','dehaze','sharpen'):raise ValueError('Unknown AI tool')
                meta=json.loads((p/'meta.json').read_text())
                params={'strength':float(query.get('strength',70)),'scale':int(query.get('scale',2)),'maxEdge':int(query.get('maxEdge',0)),'model':query.get('model','realesrgan'),'faceTexture':query.get('faceTexture','1')!='0'}
                if params['model'] not in ai.ENLARGE_BACKENDS:raise ValueError('Unknown AI enlarge model')
                if not 0<=params['maxEdge']<=30000 or params['maxEdge']%1:raise ValueError('Invalid size limit')
                if 0<params['maxEdge']<256:raise ValueError('Size limit must be at least 256 px')
                if all(k in query for k in ('cx','cy','cw','ch')):
                    crop=tuple(float(query[k]) for k in ('cx','cy','cw','ch'))
                    if not all(math.isfinite(v) for v in crop) or crop[0]<0 or crop[1]<0 or crop[2]<.005 or crop[3]<.005 or crop[0]+crop[2]>1.000001 or crop[1]+crop[3]>1.000001:raise ValueError('Invalid crop')
                    params['crop']=crop
                n=int(self.headers.get('Content-Length','0'))
                if n>8*1024*1024:raise ValueError('Painted area is too large')
                mask=self.rfile.read(n) if n else None
                label={'denoise':'AI noise reduction','detail':'Detail enhance','enlarge':'AI enlarge','remove':'Removing area','deblur':'Camera shake removal','dehaze':'Haze removal','sharpen':'AI sharpen'}[op]
                def work(job):
                    # AI edits bake pixels, so they never land on an original: a cropped photo gets a new photo made
                    # from the crop (the original keeps its crop box), an uncropped original a version sharing its RAW.
                    # A photo that is already a version, a crop photo or an AI result takes further AI edits itself
                    # (Revert AI edits undoes them). Masks, brushes and other settings never need a copy.
                    target,created=p,False
                    if has_framing(validate_recipe(meta['edit'])):
                        job.message='Making a new photo from the crop…'
                        target,_=make_crop_copy(p,meta);created=True
                        params.pop('crop',None)  # the painted area already covers the whole new photo
                    elif not (meta.get('versionOf') or meta.get('cropOf') or meta.get('ai')):
                        job.message='Making a new photo for the AI edit…'
                        target,_=make_version(p,meta,meta['edit'],'AI '+op);created=True
                    tmeta=json.loads((target/'meta.json').read_text())
                    result=ai.apply_op(INTERACTIVE_WORKER.engine,target,target/tmeta['original'],op,params,mask,job)
                    with LOCK:
                        current=json.loads((target/'meta.json').read_text())
                        history=(current.get('ai') or {}).get('ops',[])+[{'op':op,'strength':params['strength'],'scale':params['scale'],'maxEdge':params['maxEdge'],'time':time.time(),**({'model':params['model'],'faceTexture':params['faceTexture']} if op=='enlarge' else {})}]
                        keep=current.get('ai') or {}
                        current['ai']={'ops':history,'width':result['width'],'height':result['height'],
                                       'originalWidth':keep.get('originalWidth',result['originalWidth']),'originalHeight':keep.get('originalHeight',result['originalHeight'])}
                        current['width'],current['height']=result['width'],result['height']
                        atomic_json(target/'meta.json',current)
                    job.message='Updating preview…'
                    self.refresh_preview(target,current)
                    return {**result,'id':target.name,'ai':current['ai'],**({'newPhoto':current,'sourceId':p.name} if created else {})}
                return self.send(ai.start_job(op,label,work).public())
            return self.send({'error':'Not found'},404)
        except ai.AiError as e:self.send({'error':str(e)},409)
    def refresh_preview(self,p,meta):
        try:
            render(p/meta['original'],validate_recipe(meta['edit']),p/'preview.png',1600,background=True)
        except (ValueError,OSError):pass
    def choose_camera_destination(self):
        self.read_json()
        prompt='Choose where Octane copies camera originals'
        chosen=(FOLDER_CHOOSER or choose_folder_dialog)(prompt)
        if not chosen:return self.send({'cancelled':True})
        path=Path(chosen).expanduser().resolve()
        if not path.is_dir() or not os.access(path,os.W_OK):raise ValueError('Choose a writable destination folder.')
        if inside(path,LIB) or inside(LIB,path):raise ValueError('Choose a folder outside the Octane working library.')
        if any(inside(path,source['root'].parent) for source in mounted_sources(CAMERA_ROOT)):raise ValueError('Choose a folder on this PC, not on the camera card.')
        ident=uuid.uuid4().hex
        with LOCK:DESTINATIONS[ident]=path
        return self.send({'id':ident,'path':str(path)})
    def import_camera_file(self):
        req=self.read_json();file_id=req.get('fileId');destination_id=req.get('destinationId')
        if not isinstance(file_id,str) or not re.fullmatch(r'[a-f0-9]{64}',file_id) or not isinstance(destination_id,str) or not re.fullmatch(r'[a-f0-9]{32}',destination_id):raise ValueError('Choose a camera photo and destination first.')
        with LOCK:file=CAMERA_FILES.get(file_id);destination=DESTINATIONS.get(destination_id)
        if not file:raise ValueError('Refresh the camera file list before importing.')
        if not destination or not destination.is_dir():raise ValueError('Choose a destination folder first.')
        source=next((item for item in mounted_sources(CAMERA_ROOT) if item['id']==file['source_id']),None)
        path=file['path']
        if not source or path.is_symlink() or not path.is_file() or not inside(path,source['root']):raise ValueError('Camera file is no longer available.')
        stat=path.stat()
        if (stat.st_size,stat.st_mtime_ns)!=(file['size'],file['mtime_ns']) or not 0<stat.st_size<=400*1024*1024:raise ValueError('Camera file changed; refresh the list.')
        if any(inside(destination,item['root'].parent) for item in mounted_sources(CAMERA_ROOT)):raise ValueError('Destination cannot be on a camera card.')
        ident=uuid.uuid4().hex;p=LIB/ident;p.mkdir()
        try:
            original='original'+path.suffix.lower();managed=p/original
            shutil.copy2(path,managed);digest=sha256_file(managed)
            if path.stat().st_mtime_ns!=stat.st_mtime_ns or path.stat().st_size!=stat.st_size or sha256_file(path)!=digest:raise ValueError('Camera file changed during import.')
            with LOCK:
                for record in LIB.glob('*/meta.json'):
                    meta=json.loads(record.read_text())
                    if meta.get('sha256')==digest:
                        copied=copy_original(path,destination,digest)
                        shutil.rmtree(p)
                        remember_source(record,meta,copied)
                        return self.send({**meta,'duplicate':True,'copiedTo':str(copied)})
            edit=initial_edit(original)
            info=render(managed,edit,p/'preview.png',1600,background=True)
            copied=copy_original(path,destination,digest)
            # source: the copy on this PC (the card is temporary), for Show original location
            meta=dict(id=ident,name=path.name,original=original,sha256=digest,created=time.time(),edit=edit,source=str(copied),**info)
            with LOCK:atomic_json(p/'meta.json',meta)
            return self.send({**meta,'copiedTo':str(copied)})
        except BaseException:
            shutil.rmtree(p,ignore_errors=True)
            raise
    def pick_import_files(self):
        """Import photos… through the Windows file dialog, so each photo's own path is known (an upload from the
        page's file input never tells the server where a file came from). Only files picked here can be read by
        token, once, in /api/import?pick=."""
        self.read_json()
        chosen=(FILES_CHOOSER or choose_files_dialog)('Import photos')
        if not chosen:return self.send({'cancelled':True})
        files=[]
        for item in chosen:
            path=Path(item)
            if not path.is_file() or path.is_symlink() or path.suffix.lower() not in RAW_EXT|IMAGE_EXT:continue
            token=uuid.uuid4().hex
            with LOCK:PICKED[token]=path.resolve()
            files.append({'pick':token,'name':path.name,'size':path.stat().st_size})
        return self.send({'files':files,'skipped':len(chosen)-len(files)})
    def restore_photo(self,ident):
        """Undo a removal: the photo's folder comes back from the library's trash, in its old place in the order."""
        self.read_json();source=trash_dir()/ident
        with LOCK:
            if (LIB/ident).exists():raise ValueError('That photo is already back.')
            if not (source/'meta.json').is_file():raise ValueError('That removal can no longer be undone.')
            source.rename(LIB/ident)
            record=json.loads((LIB/ident/'meta.json').read_text())
        record['edit']=validate_recipe(record.get('edit',{}))
        return self.send(record)
    def empty_trash(self):
        """Delete removed photos and reverted AI layers for good once their Undo has passed."""
        for name in self.read_json().get('items',[]):
            if isinstance(name,str) and re.fullmatch(r'[a-f0-9]{32}|revert-[a-f0-9]{32}-[a-f0-9]{32}',name):
                shutil.rmtree(trash_dir()/name,ignore_errors=True)
        return self.send({'emptied':True})
    def reveal_original(self):
        """Show original location: Explorer with the photo's source file selected. Falls back to the original Octane
        keeps in its library when the import recorded no source (dropped or older imports) or the file has moved."""
        p=asset_path(self.read_json().get('id',''))
        meta=json.loads((p/'meta.json').read_text())
        source=meta.get('source')
        if not source and meta.get('versionOf'):   # a version made before sources were recorded: its photo's
            try:source=json.loads((asset_path(meta['versionOf']['id'])/'meta.json').read_text()).get('source')
            except (ValueError,OSError,KeyError,TypeError):source=None
        found=bool(source) and Path(source).is_file()
        target=Path(source) if found else p/meta['original']
        subprocess.Popen(f'explorer.exe /select,"{target}"',creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        return self.send({'path':str(target),'kind':'source' if found else 'library','missing':source if source and not found else None})
    def import_lut(self,parsed):
        """LUT and mood: import a .cube LUT (the request body, up to 32 MB; ?name= is its file name)."""
        n=int(self.headers.get('Content-Length','0'))
        if n<1 or n>film.MAX_BYTES:raise ValueError('A .cube LUT must be between 1 byte and 32 MB')
        data=self.rfile.read(n)
        try:return self.send(film.STORE.add(data,parse_qs(parsed.query).get('name',[''])[0]))
        except film.LutError as e:raise ValueError(str(e))
    def export_folder_post(self):
        """Where Save puts exports: Pictures\\Octane_Exports (created by the first Save when missing)."""
        self.read_json();folder=export_folder()
        return self.send({'folder':str(folder),'name':folder.name,'exists':folder.is_dir()})
    def save_export(self,parsed):
        """Save: the prepared file (ticket) or the posted bytes (filmstrips, collages) go straight into
        Pictures\\Octane_Exports, created when missing, under a free name. Save As (saveAs=1): the Windows Save dialog
        picks the folder and name, starting where the last Save As went; Cancel saves nothing."""
        query=parse_qs(parsed.query);ticket=query.get('ticket',[''])[0];save_as=query.get('saveAs',[''])[0]=='1'
        if ticket:
            with LOCK:item=EXPORTS.pop(ticket,None)
            if not item or item[2]<time.time():
                if item:shutil.rmtree(item[1],ignore_errors=True)
                raise ValueError('Export expired. Please try again.')
            source,temp,filename=Path(item[0]),item[1],item[3]
        else:   # the posted file goes to a temporary file first, so Save and Save As then work alike
            filename=query.get('name',['export'])[0];n=int(self.headers.get('Content-Length','0'))
            if not 0<n<=600*1024*1024:raise ValueError('Nothing to save.')
            temp=tempfile.mkdtemp(prefix='octane-save-');source=Path(temp)/'export';remaining=n
            try:
                with source.open('wb') as out:
                    while remaining:
                        chunk=self.rfile.read(min(1024*1024,remaining))
                        if not chunk:raise ValueError('Incomplete export')
                        out.write(chunk);remaining-=len(chunk)
            except BaseException:
                shutil.rmtree(temp,ignore_errors=True);raise
        try:
            name=re.sub(r'[<>:"/\\|?*\x00-\x1f]','_',Path(filename).name).strip(' .') or 'export'
            stem,ext=os.path.splitext(name)
            if save_as:
                settings=export_settings()
                chosen=(SAVE_CHOOSER or choose_save_dialog)(name,settings.get('saveAsFolder') or str(export_folder()))
                if not chosen:return self.send({'cancelled':True})
                target=Path(chosen).expanduser().resolve()
                if target.suffix.lower()!=ext.lower():target=target.with_name(target.name+ext)  # keep the real file type
                if inside(target,LIB):raise ValueError('Choose a folder outside the Octane working library.')
                if not target.parent.is_dir():raise ValueError(f'{target.parent} does not exist.')
                EXPORT_SETTINGS.parent.mkdir(parents=True,exist_ok=True);atomic_json(EXPORT_SETTINGS,{**settings,'saveAsFolder':str(target.parent)})
                if target.exists():target.unlink()  # the Save dialog asked before replacing it
            else:
                folder=export_folder()
                try:folder.mkdir(parents=True,exist_ok=True)
                except OSError as e:raise ValueError(f'Could not create {folder}: {e.strerror or e}')
                target=folder/name;k=2
                while target.exists():target=folder/f'{stem} ({k}){ext}';k+=1
            shutil.move(str(source),str(target))
        finally:
            shutil.rmtree(temp,ignore_errors=True)
        return self.send({'path':str(target),'folder':str(target.parent),'name':target.name})
    def import_raw(self,parsed):
        query=parse_qs(parsed.query);pick=query.get('pick',[''])[0];source=None
        if pick:   # a file chosen in pick_import_files: read from disk and remember where it came from
            with LOCK:path=PICKED.pop(pick,None)
            if path is None or not path.is_file():raise ValueError('That file is no longer available. Choose it again.')
            name,n,stream,source=path.name,path.stat().st_size,path.open('rb'),str(path)
        else:
            name=Path(query.get('name',['photo.raw'])[0]).name
            n,stream=int(self.headers.get('Content-Length','0')),self.rfile
        ext=Path(name).suffix.lower()
        if ext not in RAW_EXT|IMAGE_EXT:raise ValueError('Choose a camera RAW, JPEG, PNG, TIFF, GIF or PDF file.')
        if not 0<n<=400*1024*1024:raise ValueError('Photo files must be between 1 byte and 400 MB')
        ident=uuid.uuid4().hex;p=LIB/ident;p.mkdir()
        try:
            original='original'+ext;digest=hashlib.sha256();remaining=n
            try:
                with (p/original).open('wb') as file:
                    while remaining:
                        chunk=stream.read(min(1024*1024,remaining))
                        if not chunk:raise ValueError('Incomplete import')
                        file.write(chunk);digest.update(chunk);remaining-=len(chunk)
            finally:
                if source:stream.close()
            with LOCK:
                for record in LIB.glob('*/meta.json'):
                    meta=json.loads(record.read_text())
                    if meta.get('sha256')==digest.hexdigest():
                        shutil.rmtree(p);remember_source(record,meta,source)
                        return self.send({**meta,'duplicate':True})
            edit=initial_edit(original)
            info=render(p/original,edit,p/'preview.png',1600,background=True)
            meta=dict(id=ident,name=name,original=original,sha256=digest.hexdigest(),created=time.time(),edit=edit,**info,**({'source':source} if source else {}))
            with LOCK:atomic_json(p/'meta.json',meta)
            return self.send(meta)
        except BaseException:
            shutil.rmtree(p,ignore_errors=True);raise
    def do_DELETE(self):
        if not self.permitted(True):return
        try:
            profile=re.fullmatch('/api/profiles/([a-f0-9]{32})',urlparse(self.path).path)
            if profile:return self.delete_profile(profile[1])
            preset=re.fullmatch('/api/presets/([a-f0-9]{32})',urlparse(self.path).path)
            if preset:return self.delete_preset(preset[1])
            lut=re.fullmatch('/api/luts/([0-9a-f]{16})',urlparse(self.path).path)
            if lut:
                # Photos that use it keep the reference and render without a LUT until it is imported again.
                try:film.STORE.delete(lut[1])
                except film.LutError as e:raise ValueError(str(e))
                return self.send({'removed':True})
            match=re.fullmatch('/api/assets/([a-f0-9]{32})',urlparse(self.path).path)
            if not match:raise ValueError('Invalid photo ID')
            photo=asset_path(match[1])
            name=json.loads((photo/'meta.json').read_text())['name']
            if self.headers.get('X-Turbo-Remove-Name')!=name:
                return self.send({'error':'Photo removal needs a fresh confirmation. Reload Turbo and try again.'},409)
            second=BACKGROUND_WORKER.lock if BACKGROUND_WORKER is not INTERACTIVE_WORKER else nullcontext()
            # Into the library's trash, so the page can offer Undo (/api/assets/<id>/restore). /api/trash/empty, when
            # the undo bar closes, or the next start deletes it for good.
            with INTERACTIVE_WORKER.lock,second:
                with LOCK:
                    trash_dir().mkdir(exist_ok=True);shutil.rmtree(trash_dir()/photo.name,ignore_errors=True)
                    photo.rename(trash_dir()/photo.name)
            self.send({'removed':True,'undo':True})
        except (ValueError,OSError) as e:self.send({'error':str(e)},400)

def choose_folder_dialog(prompt):
    """Standalone fallback (browser mode): the Windows folder picker via PowerShell/WinForms."""
    script=("Add-Type -AssemblyName System.Windows.Forms;$d=New-Object System.Windows.Forms.FolderBrowserDialog;"
            "$d.Description=$env:OCTANE_PROMPT;$d.ShowNewFolderButton=$true;"
            "$f=New-Object System.Windows.Forms.Form;$f.TopMost=$true;"
            "if($d.ShowDialog($f) -eq 'OK'){[Console]::Out.Write($d.SelectedPath)}")
    result=subprocess.run(['powershell.exe','-NoProfile','-STA','-NonInteractive','-Command',script],capture_output=True,text=True,timeout=300,
                          env={**os.environ,'OCTANE_PROMPT':prompt},creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    if result.returncode:raise OSError('Could not open the destination chooser.')
    return result.stdout.strip() or None

def choose_files_dialog(prompt):
    """Standalone fallback (browser mode): the Windows file picker via PowerShell/WinForms, several files at once."""
    script=("Add-Type -AssemblyName System.Windows.Forms;$d=New-Object System.Windows.Forms.OpenFileDialog;"
            "$d.Title=$env:OCTANE_PROMPT;$d.Multiselect=$true;$d.Filter=$env:OCTANE_FILTER;"
            "$f=New-Object System.Windows.Forms.Form;$f.TopMost=$true;"
            "if($d.ShowDialog($f) -eq 'OK'){[Console]::Out.Write(($d.FileNames -join [Environment]::NewLine))}")
    patterns=';'.join('*'+e for e in sorted(RAW_EXT|IMAGE_EXT))
    result=subprocess.run(['powershell.exe','-NoProfile','-STA','-NonInteractive','-Command',script],capture_output=True,text=True,timeout=600,
                          env={**os.environ,'OCTANE_PROMPT':prompt,'OCTANE_FILTER':f'Photos|{patterns}|All files|*.*'},
                          creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    if result.returncode:raise OSError('Could not open the file chooser.')
    return [line for line in result.stdout.splitlines() if line.strip()] or None

EXPORT_SETTINGS = Path(os.environ.get('OCTANE_HOME') or Path(os.environ.get('LOCALAPPDATA', Path.home() / 'AppData' / 'Local')) / 'Octane') / 'export.json'

def pictures_folder():
    """The user's Pictures folder: the Windows known folder, so a Pictures library moved to OneDrive or another drive
    is found; ~/Pictures when that cannot be read."""
    try:
        class GUID(ctypes.Structure):
            _fields_=[('Data1',ctypes.c_uint32),('Data2',ctypes.c_uint16),('Data3',ctypes.c_uint16),('Data4',ctypes.c_ubyte*8)]
        folder_id=GUID.from_buffer_copy(uuid.UUID('33E28130-4E1E-4676-835A-98395C3BC3BB').bytes_le)  # FOLDERID_Pictures
        found=ctypes.c_wchar_p()
        if ctypes.windll.shell32.SHGetKnownFolderPath(ctypes.byref(folder_id),0,None,ctypes.byref(found))==0:
            try:return Path(found.value)
            finally:ctypes.windll.ole32.CoTaskMemFree(found)
    except (OSError,AttributeError,ValueError):pass
    return Path.home()/'Pictures'

def export_folder():
    """Where Save puts exports: Pictures\\Octane_Exports (the first Save creates it)."""
    return pictures_folder()/'Octane_Exports'

def export_settings():
    try:return json.loads(EXPORT_SETTINGS.read_text())
    except (OSError,ValueError):return {}

def choose_save_dialog(filename,folder):
    """Standalone fallback (browser mode): the Windows Save dialog via PowerShell/WinForms."""
    ext=os.path.splitext(filename)[1]
    script=("Add-Type -AssemblyName System.Windows.Forms;$d=New-Object System.Windows.Forms.SaveFileDialog;"
            "$d.FileName=$env:OCTANE_NAME;$d.InitialDirectory=$env:OCTANE_FOLDER;$d.Filter=$env:OCTANE_FILTER;$d.OverwritePrompt=$true;"
            "$f=New-Object System.Windows.Forms.Form;$f.TopMost=$true;"
            "if($d.ShowDialog($f) -eq 'OK'){[Console]::Out.Write($d.FileName)}")
    result=subprocess.run(['powershell.exe','-NoProfile','-STA','-NonInteractive','-Command',script],capture_output=True,text=True,timeout=600,
                          env={**os.environ,'OCTANE_NAME':filename,'OCTANE_FOLDER':folder,'OCTANE_FILTER':f'{ext[1:].upper() or "File"} (*{ext or ".*"})|*{ext or ".*"}|All files|*.*'},
                          creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    if result.returncode:raise OSError('Could not open the Save dialog.')
    return result.stdout.strip() or None

def remember_source(record,meta,source):
    """Record where a photo came from when an import finds it already in the library without a source (callers
    hold LOCK). Re-importing a photo through Import photos… or from a camera fills in Show original location."""
    if source and not meta.get('source'):
        meta['source']=str(source)
        atomic_json(record,meta)

def acquire_library_lock(lib):
    """Exclusive, non-blocking lock so two servers never write one library. Returns the open file or None."""
    handle=(lib/'.server.lock').open('a+b')
    try:
        handle.seek(0);msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        return handle
    except OSError:
        handle.close();return None

# One-time library updates bringing existing RAW photos to Lightroom's RAW defaults: (id, setting checked, values).
RAW_MIGRATIONS=[('raw-sharpening-40','sharpness',RAW_SHARPENING),('raw-color-nr-25','colorNR',RAW_COLOR_NR)]
def migrate_raw_defaults():
    """RAW photos still at 0 for a setting get Lightroom's default for it (RAW_MIGRATIONS; added 2026-10-17). Skipped:
    photos with an AI layer (crop and AI copies: their pixels are no longer the sensor's) and photos whose section for
    that setting is switched off. Runs at start, before the editor can change anything; each update is recorded in
    .migrations.json so it never runs twice. Returns {update id: photos changed}."""
    record=LIB/'.migrations.json'
    try:done=json.loads(record.read_text())
    except (OSError,ValueError):done=[]
    todo=[m for m in RAW_MIGRATIONS if m[0] not in done]
    if not todo:return {}
    changed={ident:0 for ident,_,_ in todo}
    with LOCK:
        for path in LIB.glob('*/meta.json'):
            try:meta=json.loads(path.read_text())
            except (OSError,ValueError):continue
            if Path(meta.get('original','')).suffix.lower() not in RAW_EXT or meta.get('ai'):continue
            edit=dict(meta.get('edit') or {});dirty=False
            for ident,key,values in todo:
                switched_off=any(isinstance(v,dict) and key in v for v in (edit.get('stash') or {}).values())
                if not switched_off and (edit.get(key) or 0)==0:edit.update(values);changed[ident]+=1;dirty=True
            if dirty:meta['edit']=edit;atomic_json(path,meta)
        atomic_json(record,done+[ident for ident,_,_ in todo])
    for ident,n in changed.items():
        if n:print(f'Octane: {ident}: {n} RAW photo(s) brought to the Lightroom default.')
    return changed

def start_server(data_dir=None,port=0,camera_root=None):
    """Start the loopback host. Returns (server, url, lock_file) or (None, existing_url, None) if one is running."""
    global LIB, CAMERA_ROOT
    CAMERA_ROOT=camera_root.resolve() if camera_root else None
    LIB=Path(data_dir or DEFAULT_LIBRARY).resolve();LIB.mkdir(parents=True,exist_ok=True)
    lock_file=acquire_library_lock(LIB)
    if lock_file is None:
        for _ in range(20):
            try:
                existing=json.loads((LIB/'.server.json').read_text())['url']
                if not re.fullmatch(r'http://127\.0\.0\.1:[0-9]+',existing):raise ValueError('Invalid local URL')
                return None,existing,None
            except (OSError,ValueError,KeyError):time.sleep(.25)
        raise SystemExit('Octane is already starting. Try again shortly.')
    shutil.rmtree(LIB/'.trash',ignore_errors=True)  # removals whose Undo passed while Octane was closing
    camera_profiles.open_store(LIB/'profiles')
    film.open_store(LIB/'luts')
    migrate_raw_defaults()
    server=ThreadingHTTPServer(('127.0.0.1',port),Handler)
    url=f'http://127.0.0.1:{server.server_port}'
    atomic_json(LIB/'.server.json',{'url':url,'pid':os.getpid()})
    return server,url,lock_file

def shutdown(server,lock_file=None):
    server.server_close();INTERACTIVE_WORKER.close()
    if BACKGROUND_WORKER is not INTERACTIVE_WORKER:BACKGROUND_WORKER.close()
    with LOCK:
        for output,folder,_,filename in EXPORTS.values():shutil.rmtree(folder,ignore_errors=True)
        EXPORTS.clear()
    if lock_file:lock_file.close()

def main():
    """Browser mode: run the host and open the default browser (the desktop shell in app.py is preferred)."""
    parser=argparse.ArgumentParser();parser.add_argument('--port',type=int,default=0);parser.add_argument('--data-dir',type=Path,default=DEFAULT_LIBRARY);parser.add_argument('--no-open',action='store_true');parser.add_argument('--ready-file',type=Path);parser.add_argument('--camera-volumes-root',type=Path,default=None)
    args=parser.parse_args()
    server,url,lock_file=start_server(args.data_dir,args.port,args.camera_volumes_root)
    if args.ready_file:args.ready_file.write_text(url)
    if server is None:
        print('Octane is already running at '+url,flush=True)
        if not args.no_open:webbrowser.open(url)
        return
    print('Octane is running locally at '+url,flush=True)
    print('Close this window or press Ctrl-C to stop. Your local library is retained.',flush=True)
    if not args.no_open:webbrowser.open(url)
    signal.signal(signal.SIGBREAK,lambda *a:(_ for _ in ()).throw(KeyboardInterrupt))
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:shutdown(server,lock_file)
if __name__=='__main__':main()
