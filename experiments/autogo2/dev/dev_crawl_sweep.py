import dev_crawl as C
cases=[
 (1.0,0.8,0.12),(1.0,0.8,0.16),(0.9,0.8,0.16),(1.2,0.8,0.16),
 (1.0,0.75,0.15),(1.1,0.85,0.18),(1.0,0.85,0.18),(1.2,0.85,0.20),
]
for T,duty,stride in cases:
    print("CASE T",T,"duty",duty,"stride",stride,"v",round(stride/(duty*T),3))
    C.run(T=T,duty=duty,stride=stride,lift=0.07,dur=10.0,gains=(60,80,100),kds=(1.5,2,2.5),verbose=False)
