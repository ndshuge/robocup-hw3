from pathlib import Path
from collections import deque
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def sobel(img):
    # Sobel 的两个方向梯度
    a=np.pad(img.astype(float),1,mode='edge')
    gx=np.zeros(img.shape)
    gy=np.zeros(img.shape)
    kx=np.array([[-1,0,1],[-2,0,2],[-1,0,1]])
    ky=kx.T
    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            b=a[i:i+3,j:j+3]
            gx[i,j]=(b*kx).sum()
            gy[i,j]=(b*ky).sum()
    return gx,gy

def canny(img,low=50,high=100):
    # 平滑、梯度、非极大值抑制、双阈值和滞后连接
    smooth=cv2.GaussianBlur(img.astype(float),(5,5),1.2)
    gx,gy=sobel(smooth)
    mag=np.hypot(gx,gy)
    angle=np.degrees(np.arctan2(gy,gx))%180
    h,w=img.shape
    thin=np.zeros_like(mag)
    for i in range(1,h-1):
        for j in range(1,w-1):
            a=angle[i,j]
            if a<22.5 or a>=157.5: n1,n2=mag[i,j-1],mag[i,j+1]
            elif a<67.5: n1,n2=mag[i-1,j-1],mag[i+1,j+1]
            elif a<112.5: n1,n2=mag[i-1,j],mag[i+1,j]
            else: n1,n2=mag[i-1,j+1],mag[i+1,j-1]
            if mag[i,j]>=n1 and mag[i,j]>=n2:
                thin[i,j]=mag[i,j]
    strong=thin>=high
    weak=thin>=low
    result=np.zeros((h,w),dtype=np.uint8)
    result[strong]=255
    queue=deque(map(tuple,np.argwhere(strong)))
    while queue:
        i,j=queue.popleft()
        for di in (-1,0,1):
            for dj in (-1,0,1):
                x,y=i+di,j+dj
                if 0<=x<h and 0<=y<w and weak[x,y] and not result[x,y]:
                    result[x,y]=255
                    queue.append((x,y))
    return result

def harris(img,k=0.04):
    # 二阶矩矩阵的行列式与迹
    gx,gy=sobel(img)
    a=cv2.GaussianBlur(gx*gx,(5,5),1)
    b=cv2.GaussianBlur(gx*gy,(5,5),1)
    c=cv2.GaussianBlur(gy*gy,(5,5),1)
    return a*c-b*b-k*(a+c)**2

def equalize(img):
    hist=np.zeros(256,dtype=int)
    for v in img.ravel():
        hist[v]+=1
    cdf=np.cumsum(hist)
    cmin=cdf[np.flatnonzero(hist)[0]]
    if cmin==img.size:
        return img.copy()
    table=np.clip(np.rint(255*(cdf-cmin)/(img.size-cmin)),0,255).astype(np.uint8)
    return table[img]

def main():
    root=Path(__file__).resolve().parent
    img=cv2.imread(str(root/'sudoku.png'),cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError('sudoku.png')
    img=cv2.resize(img,(320,320))
    out=root/'results'
    out.mkdir(exist_ok=True)
    gx,gy=sobel(img)
    edges=canny(img)
    r=harris(img)
    corner=(r>0.03*r.max()) & (r==cv2.dilate(r,np.ones((5,5),dtype=np.uint8)))
    marked=cv2.cvtColor(img,cv2.COLOR_GRAY2RGB)
    for y,x in np.argwhere(corner):
        cv2.circle(marked,(int(x),int(y)),2,(255,0,0),-1)
    eq=equalize(img)
    for name,images,titles in [
      ('sobel',[img,np.abs(gx),np.abs(gy),np.hypot(gx,gy)],['Original','Gx','Gy','Magnitude']),
      ('canny',[img,edges],['Original','Manual Canny']),
      ('harris',[img,marked],['Original','Harris corners']),
      ('equalize',[img,eq],['Original','Equalized'])]:
        fig,axes=plt.subplots(1,len(images),figsize=(4*len(images),4))
        for ax,data,title in zip(axes,images,titles):
            ax.imshow(data,cmap='gray')
            ax.set_title(title)
            ax.axis('off')
        fig.tight_layout()
        fig.savefig(out/(name+'.png'),dpi=150)
        plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(8,3))
    ax[0].hist(img.ravel(),bins=256,range=(0,256))
    ax[1].hist(eq.ravel(),bins=256,range=(0,256))
    ax[0].set_title('Before')
    ax[1].set_title('After')
    fig.tight_layout()
    fig.savefig(out/'histograms.png',dpi=150)
    plt.close(fig)
    print('Edge pixels:',np.count_nonzero(edges),'Corners:',np.count_nonzero(corner))

if __name__=='__main__':
    main()
