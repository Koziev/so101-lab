import dev_trot as D

cases = [
    ((60,80,100),(1.5,2.0,2.5)),
    ((150,250,350),(4,6,8)),
    ((300,500,700),(8,12,16)),
    ((500,800,1100),(12,20,26)),
    ((800,1200,1600),(20,30,40)),
    ((1200,1800,2400),(30,45,60)),
]
for gains,kds in cases:
    print("CASE",gains,kds)
    try:
        D.main(dur=8.0, ramp=1.0, gains=gains, kds=kds, k_head=0.0, k_yawrate=0.0, k_lat=0.0, verbose=False)
    except Exception as e:
        print("ERR",e)
