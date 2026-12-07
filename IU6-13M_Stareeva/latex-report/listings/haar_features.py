def haar_features(X):
    a=X.copy(); bands=[]
    for _ in range(4):
        d=(a[:,::2]-a[:,1::2])/np.sqrt(2)
        a=(a[:,::2]+a[:,1::2])/np.sqrt(2)
        bands.append(d)
    out=[]
    for b in [a]+bands[::-1]:
        for block in np.split(b,4,axis=1):
            out.extend([np.sqrt(np.mean(block**2,axis=1)),np.max(np.abs(block),axis=1),block.mean(axis=1)])
    return np.column_stack(out) # 5 subbands * 4 blocks * 3 summaries = 60
