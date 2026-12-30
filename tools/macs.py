"""MACs of the pl-cs-sk encoder per second of audio, full-context window of W seconds."""
dims=[192,256,384,512,384,256]; ff=[512,768,1024,1536,1024,768]; nl=[2,2,3,3,3,2]; ds=[1,2,4,8,4,2]
heads=[4,4,4,8,4,4]; ker=[31,31,15,15,15,31]; qd,pd,vd=32,4,12
for W in (5,10,20):
    T=50*W; lin=att=dw=0; peak=0; bits=0
    for d,f,n,s,h,k in zip(dims,ff,nl,ds,heads,ker):
        t=T//s
        ffw=sum(2*d*x for x in (f*3//4,f,f*5//4))
        l=ffw + d*(h*(2*qd+pd)) + 2*(2*d*h*vd) + (d*3*(d*3//4)+d*(d*3//4)) + 2*(2*d*d+d*d)
        lin+=n*t*l; bits+=n*l
        att+=n*(h*t*t*(qd+pd)+2*h*t*t*vd+t*t*(d*3//4))
        dw+=n*2*t*d*(k+k//2+1)
        peak=max(peak,h*t*t)
    # front end: conv 3x3 1->8->32->128, ConvNeXt, projection
    fe=2*T*80*9*8+T*39*9*8*32+T*19*9*32*128
    cn=T*19*(2*128*384); cd=T*19*49*128; out=T*2432*192
    tot=lin+att+dw+fe+cn+cd+out
    g=lambda x:f'{x/W/1e6:7.0f}'
    print(f'W={W:2}s  M MAC per s of audio: linear{g(lin)} attention{g(att)} depthwise{g(dw)} front{g(fe+cn+cd+out)} (convnext pw{g(cn)})  TOTAL{g(tot)}; linear weights {bits/1e6:.1f}M; attention matrix {peak/1e6:.2f}M entries')
