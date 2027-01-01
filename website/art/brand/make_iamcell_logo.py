#!/usr/bin/env python3
"""The IAMCell logo: the serpent double helix rising out of a black hole toward a spark of light, with the name set beside it.
Original artwork drawn in code. Writes iamcell_logo_scene.jpg (no lettering), iamcell_logo.png (with lettering) and
iamcell_logo_mark.png (square mark) into OUTDIR. Usage: make_iamcell_logo.py OUTDIR"""
import sys, os
OUT=sys.argv[1]; os.makedirs(OUT, exist_ok=True)
import numpy as np, math, random
from PIL import Image, ImageDraw, ImageFilter
W,H=2400,1350; rng=np.random.default_rng(7); random.seed(7)
yy,xx=np.mgrid[0:H,0:W].astype(np.float32)
img=np.zeros((H,W,3),np.float32)
# --- deep space: dark everywhere, distant stars and galaxies
img=np.zeros((H,W,3),np.float32)+np.array([0.008,0.009,0.018])
for cx_,cy_,r_,c_ in ((600,300,700,(0.030,0.020,0.060)),(1900,500,650,(0.015,0.025,0.055)),(1200,1100,800,(0.020,0.012,0.030))):
    img+=np.exp(-((xx-cx_)**2+(yy-cy_)**2)/(2*r_*r_))[...,None]*np.array(c_)
n=9000; sx=rng.integers(0,W,n); sy=rng.integers(0,H,n); sb=rng.random(n)**4
tint=np.array([[0.85,0.9,1.0],[1.0,0.92,0.80],[1.0,1.0,1.0],[0.80,0.85,1.0]])
for x,y,b_ in zip(sx,sy,sb): img[y,x]+=b_*tint[rng.integers(0,4)]*1.4
for _ in range(60):   # bright stars with a soft halo
    x,y=rng.integers(0,W),rng.integers(0,H); r2=(xx[max(0,y-12):y+13,max(0,x-12):x+13]-x)**2+(yy[max(0,y-12):y+13,max(0,x-12):x+13]-y)**2
    img[max(0,y-12):y+13,max(0,x-12):x+13]+=np.exp(-r2/4.0)[...,None]*tint[rng.integers(0,4)]*rng.uniform(0.5,1.5)
for _ in range(38):   # distant galaxies: small tilted glowing ellipses with brighter cores
    gx,gy=rng.uniform(0,W),rng.uniform(0,H); a_=rng.uniform(6,34); b2=a_*rng.uniform(0.25,0.7); t_=rng.uniform(0,np.pi)
    x0_,x1_=int(max(0,gx-3*a_)),int(min(W,gx+3*a_)); y0_,y1_=int(max(0,gy-3*a_)),int(min(H,gy+3*a_))
    X=xx[y0_:y1_,x0_:x1_]-gx; Y=yy[y0_:y1_,x0_:x1_]-gy; u=X*np.cos(t_)+Y*np.sin(t_); v=-X*np.sin(t_)+Y*np.cos(t_)
    q=(u/a_)**2+(v/b2)**2; col_=np.array([rng.uniform(0.7,1.0),rng.uniform(0.6,0.85),rng.uniform(0.5,1.0)])
    img[y0_:y1_,x0_:x1_]+=(0.10*np.exp(-q*2)+0.35*np.exp(-q*30))[...,None]*col_*rng.uniform(0.4,1.2)
img=np.clip(img,0,None)

# --- Leo and Virgo, quietly in the background (true relative positions from RA/Dec, north up, east left, the pair turned as the sky turns
#     through the night; no lines, no labels; Regulus and Spica only a little brighter than the brightest field stars)
STARS=[("Regulus",152.093,11.967,1.35),("Algieba",154.993,19.842,2.08),("Denebola",177.265,14.572,2.14),("Zosma",168.527,20.524,2.56),
 ("Ras Elased Australis",146.463,23.774,2.98),("Chertan",168.560,15.430,3.33),("Adhafera",154.173,23.417,3.43),("eta Leo",151.833,16.763,3.48),
 ("omicron Leo",145.288,9.892,3.52),("Rasalas",148.191,26.007,3.88),("rho Leo",158.203,9.307,3.85),("iota Leo",170.981,10.529,3.94),
 ("Spica",201.298,-11.161,0.97),("Porrima",190.415,-1.449,2.74),("Vindemiatrix",195.544,10.959,2.79),("Heze",203.673,-0.596,3.37),
 ("Minelauva",193.901,3.398,3.38),("Zavijava",177.674,1.765,3.61),("109 Vir",221.562,1.893,3.72),("mu Vir",220.765,-5.658,3.88),
 ("Zaniah",184.976,-0.667,3.89),("nu Vir",176.465,6.529,4.04),("omicron Vir",181.303,8.733,4.12),("iota Vir",214.004,-6.001,4.08),("tau Vir",210.412,1.544,4.26)]
ra0,de0=math.radians(180.0),math.radians(6.0)
def gnom(ra,de):
    ra,de=math.radians(ra),math.radians(de); c=math.sin(de0)*math.sin(de)+math.cos(de0)*math.cos(de)*math.cos(ra-ra0)
    return (-math.cos(de)*math.sin(ra-ra0)/c, (math.cos(de0)*math.sin(de)-math.sin(de0)*math.cos(de)*math.cos(ra-ra0))/c)   # east to the left
pts={n:gnom(r,d) for n,r,d,m in STARS}
ra0,de0=math.radians(183.5),math.radians(7.5); pts={n:gnom(r,d) for n,r,d,m in STARS}
sc=10.0*180/math.pi; CX,CY=1900,262   # about 10 px per degree, north up, east left: one small patch of real sky above 'Cell'
def place(n): return CX+sc*pts[n][0], CY-sc*pts[n][1]
for n,r,d,m in STARS:
    X,Y=place(n); X,Y=int(round(X)),int(round(Y))
    if not (12<=X<W-12 and 12<=Y<H-12): continue
    amp=1.05*10**(-0.25*(m-2.0)); amp=min(amp,1.6); col=np.array([0.92,0.95,1.0]) if n!="Regulus" else np.array([0.85,0.9,1.0])
    if n in ("Spica",): col=np.array([0.80,0.88,1.0])
    r2=(xx[Y-12:Y+13,X-12:X+13]-X)**2+(yy[Y-12:Y+13,X-12:X+13]-Y)**2
    img[Y-12:Y+13,X-12:X+13]+=np.exp(-r2/(3.6+2.2*max(0,3.0-m)))[...,None]*col*amp
print("constellation positions:",{n:tuple(int(c) for c in place(n)) for n,_r,_d,_m in STARS})
# --- the spark of light above the serpents: a translucent sphere with a corona of golden filaments and a burst
zx,zy,R=1200,150,92; dx,dy=xx-zx,yy-zy; r=np.hypot(dx,dy); th=np.arctan2(dy,dx)
inside=np.clip(1-r/R,0,1)
body=(0.10+0.25*inside**0.6)*(r<R)
img+=body[...,None]*np.array([0.35,0.55,0.85])
fil=np.zeros_like(r)
for k in range(18):
    f=rng.uniform(30,140); ph=rng.uniform(0,6.28); fil+=rng.uniform(0.3,1.0)*np.maximum(0,np.sin(f*th+ph+0.02*r))**6
fil/=fil.max()
cor=np.exp(-((r-R)/9)**2)*1.6+np.exp(-np.maximum(r-R,0)/35)*(r>R)*(0.35+0.9*fil)
img+=cor[...,None]*np.array([1.0,0.72,0.30])
bx,by=zx+R*math.cos(1.5708),zy+R*math.sin(1.5708)
br=np.hypot(xx-bx,yy-by); bt=np.arctan2(yy-by,xx-bx)
burst=2.8*np.exp(-br/14)+1.2*np.exp(-br/60)+0.7*np.exp(-br/130)*(np.maximum(0,np.cos(4*bt))**30)
img+=burst[...,None]*np.array([1.0,0.97,0.88])
# --- the black hole and its disk
cx,cy=1200,1020; Rs=130; tilt=0.24; r_in,r_out=Rs*1.3,Rs*7.6
dxd=xx-cx; dyd=(yy-cy)/tilt; rd=np.hypot(dxd,dyd); thd=np.arctan2(dyd,dxd)
tex=np.zeros_like(rd); lr=np.log(rd+1)
for k in range(60):
    f=rng.uniform(20,260); m=rng.integers(1,14)*rng.choice([-1,1]); ph=rng.uniform(0,6.28); tex+=rng.uniform(0.3,1)*np.sin(f*lr+m*thd+ph+2.5*np.sin(3*thd+k))
tex=tex/np.abs(tex).max(); grain=rng.random(tex.shape).astype(np.float32)
tex=np.clip(0.62+0.38*tex+0.10*(grain-0.5),0,None)
clump=0.75+0.25*np.sin(5*thd+3*lr)*np.sin(2*thd-7*lr+1.3); tex=tex*clump
prof=np.clip((rd-r_in)/30,0,1)*(r_in/np.maximum(rd,1))**1.05*np.clip((r_out-rd)/(0.6*r_out),0,1)
dop=1+0.55*np.cos(thd-math.pi)  # brighter on the approaching (left) side
I=prof*tex*dop*2.6
def disk_color(I):
    c=np.stack([np.clip(I*1.25,0,1.6),np.clip(I*0.72,0,1.3),np.clip(I*0.30,0,1.0)],-1)
    hot=np.clip(I-0.9,0,None)[...,None]; return c+hot*np.array([0.5,0.6,0.7])
back=(dyd<0); front=~back
alpha_disk=np.clip(I*0.9,0,0.92)[...,None]
col=disk_color(I)
img=img*(1-alpha_disk*back[...,None])+col*back[...,None]*np.clip(I,0,1.2)[...,None]*0.9
d=np.hypot(xx-cx,yy-cy); a=np.arctan2(yy-cy,xx-cx)
arc=np.exp(-((d-Rs*1.32)/(Rs*0.16))**2)*np.clip(-np.sin(a),0,1)**0.6*(1+0.4*np.cos(a-math.pi))
ring=np.exp(-((d-Rs*1.05)/4.0)**2)*1.4*(yy<cy+Rs*0.15)
img+=(arc*1.5)[...,None]*np.array([1.0,0.62,0.28])+ring[...,None]*np.array([1.0,0.85,0.6])
sh=np.clip((d-Rs)/4,0,1); img*=sh[...,None]
img=np.clip(img,0,None)
base=img.copy()
# --- the serpent helix (drawn at 2x on its own layer)
S=2; L=Image.new("RGBA",(W*S,H*S),(0,0,0,0)); dr=ImageDraw.Draw(L)
y0,y1=cy-Rs*0.55,330; turns=2.3
def P(t,ph):
    A=24+96*t**0.9; w=8+19*t**0.8
    x=cx+A*math.sin(2*math.pi*turns*t+ph); y=y0+(y1-y0)*t; z=math.cos(2*math.pi*turns*t+ph); return x,y,z,w
def sprite(rad, light=1.0):
    n=int(rad*2)+2; yy2,xx2=np.mgrid[0:n,0:n].astype(np.float32); c=(n-1)/2
    u=(xx2-c)/rad; v=(yy2-c)/rad; q=u*u+v*v; inside=q<=1
    nz=np.sqrt(np.clip(1-q,0,1)); lam=np.clip(-0.45*u-0.55*v+0.7*nz,0,1)
    spec=np.clip(-0.45*u-0.55*v+0.7*nz,0,1)**18
    scale=0.82+0.18*np.cos(9*u+5*v)*np.cos(9*u-5*v)
    rgb=np.stack([150+95*lam,100+80*lam,42+50*lam],-1)*scale[...,None]*light+spec[...,None]*np.array([90,80,60])
    al=inside*np.clip((1-q)*6,0,1)*255
    return Image.fromarray(np.dstack([np.clip(rgb,0,255),al]).astype(np.uint8),"RGBA")
cache={}
def stamp(x,y,rad,dark,alpha):
    key=(int(rad*S),round(dark,1))
    if key not in cache: cache[key]=sprite(key[0],key[1])
    sp=cache[key]
    if alpha<1: sp=sp.copy(); sp.putalpha(sp.getchannel("A").point(lambda p: int(p*alpha)))
    L.alpha_composite(sp,(int(x*S-sp.width/2),int(y*S-sp.height/2)))
N=520; segs=[]
for ph in (0,math.pi):
    for i in range(N+1):
        t=i/N; x,y,z,w=P(t,ph); segs.append((z,t,x,y,w,ph))
items=[]
for j in range(1,36):
    t=j/36; xa,ya,za,wa=P(t,0); xb,yb,zb,wb=P(t,math.pi); items.append((min(za,zb)+0.01,"rung",t,xa,ya,xb,yb,j))
for sgm in segs: items.append((sgm[0],"seg")+sgm[1:])
items.sort(key=lambda it:it[0])
for it in items:
    if it[1]=="rung":
        _,_,t,xa,ya,xb,yb,j=it; fade=min(1,max(0,(t-0.06)/0.16))
        dr.line([(xa*S,ya*S),(xb*S,yb*S)],fill=(125,92,46,int(220*fade)),width=int(4*S*(0.6+t)))
        if j%4==0:
            mx,my=(xa+xb)/2,(ya+yb)/2; rr=5+6*t; kind=(j//4)%3; A_=int(255*fade)
            box=[(mx-rr)*S,(my-rr)*S,(mx+rr)*S,(my+rr)*S]
            if kind==0: dr.ellipse(box,fill=(255,90,200,A_),outline=(255,255,255,A_),width=2*S)
            elif kind==1: dr.ellipse(box,fill=(10,10,20,A_),outline=(240,244,255,A_),width=3*S)
            else: dr.ellipse(box,fill=(10,10,20,A_),outline=(255,90,200,A_),width=3*S); dr.pieslice(box,90,270,fill=(255,90,200,A_))
    else:
        z,_,t,x,y,w,ph=it; fade=min(1,max(0,(t-0.02)/0.18)); stamp(x,y,w,0.62+0.38*(z+1)/2,fade)
for side in (-1,1):
    ph=0 if side>0 else math.pi; x0,y0_,z0,w0=P(1.0,ph)
    ang=math.radians(-90+side*55); neck=[(x0+side*6*k, y0_-10*k) for k in range(6)]
    for (nx,ny) in neck: stamp(nx,ny,w0*0.95,1.0,1)
    hx,hy=neck[-1]
    for k in range(10):
        f=k/9; rad=w0*(1.35-0.6*f)*(1.15 if k<4 else 1.0)
        stamp(hx+math.cos(ang)*k*w0*0.33, hy+math.sin(ang)*k*w0*0.33, rad, 1.05, 1)
    ex,ey=hx+math.cos(ang)*w0*1.5+math.cos(ang-side*math.pi/2)*w0*0.42, hy+math.sin(ang)*w0*1.5+math.sin(ang-side*math.pi/2)*w0*0.42
    er=w0*0.26; dr.ellipse([(ex-er)*S,(ey-er)*S,(ex+er)*S,(ey+er)*S],fill=(244,196,70,255),outline=(60,40,15,255),width=S)
    dr.ellipse([(ex-er*0.22)*S,(ey-er*0.85)*S,(ex+er*0.22)*S,(ey+er*0.85)*S],fill=(12,8,4,255))
    tx,ty=hx+math.cos(ang)*w0*3.4, hy+math.sin(ang)*w0*3.4
    dr.line([(hx+math.cos(ang)*w0*2.2)*S,(hy+math.sin(ang)*w0*2.2)*S,tx*S,ty*S],fill=(70,48,20,255),width=int(1.6*S))
L=L.resize((W,H),Image.LANCZOS); La=np.asarray(L).astype(np.float32)/255.0
gl=np.exp(-((xx-cx)**2/(2*150**2)+(yy-(y1+y0)/2)**2/(2*360**2)))*0.35+np.exp(-((xx-cx)**2+(yy-(y1-90))**2)/(2*130**2))*0.9
img=base+(gl*sh)[...,None]*np.array([0.95,0.75,0.40])
a=La[...,3:4]; img=img*(1-a)+La[...,:3]*a*1.05
img=img*(1-alpha_disk*front[...,None]*0.85)+col*front[...,None]*np.clip(I,0,1.2)[...,None]*0.95
im8=np.clip(img,0,None); bright=np.clip(im8-0.8,0,None)
b=Image.fromarray((np.clip(bright/2,0,1)*255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(18))
im8=im8+np.asarray(b).astype(np.float32)/255*0.9
out=np.clip(1-np.exp(-im8*1.15),0,1)**(1/1.1)
SCENE=Image.fromarray((out*255).astype(np.uint8))
SCENE.save(os.path.join(OUT,"iamcell_logo_scene.jpg"),quality=93)
SCENE.crop((525,0,1875,1350)).save(os.path.join(OUT,"iamcell_logo_mark.png"))
from PIL import ImageFont
def bask(size, want=("SemiBold","Bold")):
    p="/System/Library/Fonts/Supplemental/Baskerville.ttc"
    for w in want:
        for i in range(8):
            try:
                f=ImageFont.truetype(p,size,index=i)
                if w.lower() in " ".join(f.getname()).lower(): return f
            except Exception: break
    return ImageFont.truetype(p,size,index=0)
def reg(size): return ImageFont.truetype("/System/Library/Fonts/Supplemental/Baskerville.ttc",size,index=0)
lay=Image.new("RGBA",SCENE.size,(0,0,0,0)); d=ImageDraw.Draw(lay)
big=bask(252); sub=reg(42); inst=ImageFont.truetype("/System/Library/Fonts/Avenir Next.ttc",22) if os.path.exists("/System/Library/Fonts/Avenir Next.ttc") else reg(22)
GOLD=(244,216,144,255); SOFT=(232,220,192,255)
d.text((1050,495),"IAM",font=big,fill=GOLD,anchor="ra"); d.text((1350,495),"Cell",font=big,fill=GOLD,anchor="la")
d.text((1050,790),"Physics of Informational Fidelity",font=sub,fill=SOFT,anchor="ra"); d.text((1350,790),"Metrology of the Methylome",font=sub,fill=SOFT,anchor="la")
t="  ".join("IAMPERFORMANCE INTER-DOMAIN RESEARCH INSTITUTE".split(" ")); t=" ".join(t)
d.text((1200,1305),t,font=inst,fill=(174,187,214,255),anchor="mm")
glow=Image.new("RGBA",SCENE.size,(0,0,0,0)); g=ImageDraw.Draw(glow)
g.text((1050,495),"IAM",font=big,fill=(255,200,90,170),anchor="ra"); g.text((1350,495),"Cell",font=big,fill=(255,200,90,170),anchor="la")
glow=glow.filter(ImageFilter.GaussianBlur(22))
logo=Image.alpha_composite(Image.alpha_composite(SCENE.convert("RGBA"),glow),lay).convert("RGB")
logo.save(os.path.join(OUT,"iamcell_logo.png")); print("logo written to",OUT)
