"""Experimental rectangular-control candidate, isolated from live G4."""
import cv2
import numpy as np

def rectangle_candidates(im):
    im = im.copy()
    im.thumbnail((640,640))
    rgb=np.asarray(im)
    h,w=rgb.shape[:2]
    # Channel-wise edges retain colored cards with similar luminance.
    smooth=cv2.GaussianBlur(rgb,(3,3),0)
    edges=np.bitwise_or.reduce([cv2.Canny(smooth[:,:,c],16,40) for c in range(3)])
    contours,_=cv2.findContours(edges,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    scored=[]
    for contour in contours:
        x,y,bw,bh=cv2.boundingRect(contour)
        area=bw*bh
        if not (.00030*h*w <= area <= .045*h*w and bw>=12 and bh>=11 and .40<=bw/bh<=4):
            continue
        if min(x,y,w-x-bw,h-y-bh)<2:
            continue
        density=cv2.contourArea(contour)/area
        if density<.73:
            continue
        contour_length=cv2.arcLength(contour,True)
        corners=len(cv2.approxPolyDP(contour,.045*contour_length,True))
        if not 4<=corners<=6:
            continue
        v=edges[y:y+bh,x:x+bw]
        supports=(v[:3].any(axis=0).mean(),v[-3:].any(axis=0).mean(),
                  v[:,:3].any(axis=1).mean(),v[:,-3:].any(axis=1).mean())
        if min(supports)<.45:
            continue
        scored.append((density+sum(supports)/4,(x,y,x+bw,y+bh)))
    selected=[]
    for score, b in sorted(scored,reverse=True):
        ax,ay,bx,by=b
        if any((max(0,min(bx,dx)-max(ax,cx))*max(0,min(by,dy)-max(ay,cy)))/
               min((bx-ax)*(by-ay),(dx-cx)*(dy-cy))>.65 for cx,cy,dx,dy in selected):
            continue
        selected.append(b)
    return tuple((round((x0+x1)*500/w),round((y0+y1)*500/h),round(x0*1000/w),round(y0*1000/h),
                  round(x1*1000/w),round(y1*1000/h)) for x0,y0,x1,y1 in selected[:14])
