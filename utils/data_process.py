import imp
import sys
import os

from scipy import rand
sys.path.append(os.path.abspath('.'))
import cv2
import numpy as np
import random
import math
import json
from utils.configure import class_dict
from utils.data_enhancement import *

def sort_clockwise(points):#顺时针排序
    def firstdim(elem):
        return elem[0]
    points.sort(key=firstdim,reverse=False)
    points_by_x=points
    if points_by_x[0][1]<points_by_x[1][1]:
        tl=points_by_x[0]
        bl=points_by_x[1]
    else:
        tl=points_by_x[1]
        bl=points_by_x[0]
    if points_by_x[2][1]<points_by_x[3][1]:
        tr=points_by_x[2]
        br=points_by_x[3]
    else:
        tr=points_by_x[3]
        br=points_by_x[2]

    return [tl,tr,br,bl]

def random_padding(img,img_sz_wh):
    img_h,img_w=img.shape[0],img.shape[1]
    x_offset=int(img_sz_wh[0]*img_h/img_sz_wh[1]-img_w) if img_sz_wh[0]*img_h/img_sz_wh[1]-img_w>=0 else 0 
    y_offset=int(img_sz_wh[1]*img_w/img_sz_wh[0]-img_h) if img_sz_wh[0]*img_h/img_sz_wh[1]-img_w<0 else 0
    up_offset=random.randint(0,y_offset)
    # up_offset=10
    down_offset=y_offset-up_offset
    left_offset=random.randint(0,x_offset)
    right_offset=x_offset-left_offset
    if len(img.shape)==2:
        img = np.pad(img, pad_width=[(up_offset, down_offset), (left_offset, right_offset)], mode='constant', constant_values=random.randint(0,255))
    elif len(img.shape)==3:
        img = np.pad(img, pad_width=[(up_offset, down_offset), (left_offset, right_offset),(0,0)], mode='constant', constant_values=random.randint(0,255))
    else:
        raise ValueError
    x_ratio=img_sz_wh[0]/img.shape[1]
    y_ratio=img_sz_wh[1]/img.shape[0]
    img=cv2.resize(img,tuple(img_sz_wh))
    return img,up_offset,down_offset,left_offset,right_offset,x_ratio,y_ratio

def calc_gaussian_r(w,h,overlap):
    if overlap<=0:
        raise ZeroDivisionError
    ###case 1 pre_box surround gt_box
    a=4*overlap
    b=2*overlap*(h+w)
    c=(overlap-1)*h*w
    # r1=(-b+math.sqrt(b**2-4*a*c))/(2*a)
    r1=(-b+math.sqrt(b**2-4*a*c))/2

    ###case 2 gt_box surround pre_box
    a=4
    b=-2*(h+w)
    c=(1-overlap)*h*w
    # r2=(-b+math.sqrt(b**2-4*a*c))/(2*a)
    r2=(-b+math.sqrt(b**2-4*a*c))/2

    ###case 3 pre_box and gt_box overlapping
    a=1
    b=-(w+h)
    c=((1-overlap)*h*w)/(1+overlap)
    # r3=(-b+math.sqrt(b**2-4*a*c))/(2*a)
    r3=(-b+math.sqrt(b**2-4*a*c))/2

    return min(r1,r2,r3)

def gen_data(img_path:str,label_path:str,img_sz_wh:tuple=(416,320),scale=0.25,overlap:float=0.7,batch_size=8,epoch=100000,enhancementable=True):
    imgs=[]
    heatmaps=[]
    offsets=[]
    whs=[]
    for _ in range(epoch):
        label_files=os.listdir(label_path)
        scale_w=int(img_sz_wh[0]*scale)
        scale_h=int(img_sz_wh[1]*scale)
        
        random.shuffle(label_files)
        
        for label_file in label_files:
            objs=[]
            
            # print(label_file)
            label_prefix=label_file.split('.')[0]
            img_name=img_path+'/'+label_prefix+'.jpg'
            label_file_name=label_path+'/'+label_file
            
            if not os.path.exists(img_name):
                continue
            
            img_src=cv2.imread(img_name,0)
            if img_src is None:
                continue
            
            if 'json' in label_file:
                with open(label_file_name,mode='r',encoding='utf-8') as js:
                    js_data=json.load(js)
                    shapes=js_data['shapes']
                    for shape in shapes:
                        if shape['shape_type']=='rectangle':
                            points_t=shape['points']
                            x1,y1,x2,y2,x3,y3,x4,y4=points_t[0][0],points_t[0][1],points_t[1][0],points_t[0][1],points_t[1][0],points_t[1][1],points_t[0][0],points_t[1][1]
                            cls_str=shape['label']
                            objs.append([x1,y1,x2,y2,x3,y3,x4,y4,cls_str,shape['group_id']])
                        if shape['shape_type']=='point':
                            points_t=shape['points']
                            x1,y1,x2,y2,x3,y3,x4,y4=points_t[0][0],points_t[0][1],points_t[0][0],points_t[0][1],points_t[0][0],points_t[0][1],points_t[0][0],points_t[0][1]
                            cls_str='fingertip'
                            objs.append([x1,y1,x2,y2,x3,y3,x4,y4,cls_str,shape['group_id']])
            
            ####################data enhencement###################
            if enhancementable:
                if random.random()<0.2:
                    if random.random()<0.5:
                        img_src=random_brightness(img_src)
                    else:
                        img_src=random_contrast(img_src)
                if random.random()<0.3:#rotation 90 degree
                    img_src=cv2.transpose(img_src)
                    for i in range(len(objs)):
                        for j in range(0,8,2):
                            objs[i][j],objs[i][j+1]=objs[i][j+1],objs[i][j]
                if random.random()<0.3:
                    orientation=random.randint(-1,1)
                    img_src=cv2.flip(img_src,orientation)
                    img_h,img_w=img_src.shape[0],img_src.shape[1]
                    for i in range(len(objs)):
                        if orientation == -1:
                            for j in range(0,8,2):
                                objs[i][j]=img_w-objs[i][j]-1
                            for j in range(1,8,2):
                                objs[i][j]=img_h-objs[i][j]-1
                        if orientation == 0:
                            for j in range(1,8,2):
                                objs[i][j]=img_h-objs[i][j]-1
                        if orientation == 1:
                            for j in range(0,8,2):
                                objs[i][j]=img_w-objs[i][j]-1
                        x1,y1,x2,y2,x3,y3,x4,y4,cls_str,group_id=objs[i]
                        pts=sort_clockwise([[x1,y1],[x2,y2],[x3,y3],[x4,y4]])
                        objs[i]=pts[0][0],pts[0][1],pts[1][0],pts[1][1],pts[2][0],pts[2][1],pts[3][0],pts[3][1],cls_str,group_id
                
                if random.random()<0.3:
                    img_src=gasuss_noise(img_src)
                if random.random()<0.3:
                    img_src=sp_noise(img_src,prob=0.001)
                if random.random()<0.3:
                    ksize=[3,5,7]
                    ks_index=random.randint(0,2)
                    img_src=cv2.GaussianBlur(img_src,ksize=(ksize[ks_index],ksize[ks_index]),sigmaX=0,sigmaY=0)
            # for x1,y1,x2,y2,x3,y3,x4,y4,cls_str,group_id in objs:
            #     cv2.rectangle(img_src,(int(x1),int(y1)),(int(x3),int(y3)),(255))
            # cv2.imshow('src',img_src)
            
            #################################################################
            img_deform,up_offset,down_offset,left_offset,right_offset,x_ratio,y_ratio=random_padding(img_src,img_sz_wh)
            img_deform_f=img_deform.astype(np.float32)
            img_deform_f-=127.5
            img_deform_f/=127.5  

            x_ratio=scale*x_ratio
            y_ratio=scale*y_ratio
            # if 'txt' in label_file:
            #     with open(label_file_name,mode='r',encoding='utf-8') as label_file:
            #             lines=label_file.readlines()
            #             for line in lines:
            #                 line=line.strip('\n')
            #                 x1,y1,x2,y2,x3,y3,x4,y4=map(np.float32,line.split(',')[:8])
            #                 # class_index=class_dict.find(line.split(',')[8])
            #                 cls_str=line.split(',')[8]
            #                 objs.append([x1,y1,x2,y2,x3,y3,x4,y4,cls_str])
            

            ###########################calculate r##########################
            objs_t=[]
            for x1,y1,x2,y2,x3,y3,x4,y4,cls_str,group_id in objs:
                points=[[x_ratio*(x1+left_offset),y_ratio*(y1+up_offset)],\
                    [x_ratio*(x2+left_offset),y_ratio*(y2+up_offset)],\
                        [x_ratio*(x3+left_offset),y_ratio*(y3+up_offset)],\
                            [x_ratio*(x4+left_offset),y_ratio*(y4+up_offset)]]
                # points=sort_clockwise(points)
                cx=(points[0][0]+points[2][0])/2
                cy=(points[0][1]+points[2][1])/2
                w=points[2][0]-points[0][0]
                h=points[2][1]-points[0][1]
                if w>0 and h>0:
                    r=calc_gaussian_r(w,h,overlap)
                else:
                    r=0
                objs_t.append([cx,cy,w,h,r,cls_str,group_id])
            
            new_objs=[]
            for cx_1,cy_1,w_1,h_1,r_1,cls_str_1,group_id_1 in objs_t:
                if r_1==0:
                    for cx_2,cy_2,w_2,h_2,r_2,cls_str_2,group_id_2 in objs_t:
                        if group_id_1==group_id_2 and r_2!=0:
                            r_1=0.5*r_2
                            # r_1=0.1*max(w,h)
                            break
                    if r_1 == 0:
                        r=5
                new_objs.append([cx_1,cy_1,w_1,h_1,r_1,cls_str_1])                        
                    
            #########calculate heatmap########
            heatmap=np.zeros([scale_h,scale_w,len(class_dict)],dtype=np.float32)
            wh=np.zeros([scale_h,scale_w,2],dtype=np.float32)
            center_offset=np.zeros([scale_h,scale_w,2],dtype=np.float32)
            
            for cx,cy,w,h,r,cls_str in new_objs:
                if cls_str not in class_dict:
                    continue
                class_index=class_dict.index(cls_str)

                mask=np.zeros(shape=(scale_h,scale_w),dtype=np.uint8)
                mask=(cv2.circle(mask,(math.floor(cx),math.floor(cy)),int(r+1),(255),-1)/255).astype(np.float32)
                x=np.array(np.arange(0,scale_h*scale_w)).reshape([scale_h,scale_w])%scale_w
                y=np.array(np.arange(0,scale_h*scale_w)).reshape([scale_h,scale_w])//scale_w
                delta=2*(r/3)**2+0.1
                heatmap_t=np.where(mask>=1,np.exp((-(x-math.floor(cx))**2-(y-math.floor(cy))**2)/delta),0)

                heatmap[:,:,class_index]=np.where(heatmap_t>=heatmap[:,:,class_index],heatmap_t,heatmap[:,:,class_index])
                center_offset[:,:,0]+=np.where(heatmap_t>=1,cx-math.floor(cx),0)
                center_offset[:,:,1]+=np.where(heatmap_t>=1,cy-math.floor(cy),0)
                wh[:,:,0]+=np.where(heatmap_t>=1,w/scale_w,0)
                wh[:,:,1]+=np.where(heatmap_t>=1,h/scale_h,0)

            # img_deform_rsize=cv2.resize(img_deform,((int)(img_sz_wh[0]*scale),(int)(img_sz_wh[1]*scale)))
            # hm=((np.sum(heatmap,axis=-1)*255).astype(np.uint8)+img_deform_rsize).astype(np.uint8)
            # cv2.imshow('heatmap',hm)
            # cv2.waitKey()
            # cv2.imwrite('test.jpg',hm)

            imgs.append(img_deform_f)
            heatmaps.append(heatmap)
            offsets.append(center_offset)
            whs.append(wh)
            
            if len(heatmaps)>=batch_size:
                yield np.array(imgs).astype(np.float32) if len((np.array(imgs).astype(np.float32)).shape)==4 else np.expand_dims(np.array(imgs).astype(np.float32),axis=-1),\
                np.array(heatmaps).astype(np.float32),\
                np.array(offsets).astype(np.float32),\
                np.array(whs).astype(np.float32)
                imgs=[]
                heatmaps=[]
                offsets=[]
                whs=[]

if __name__=="__main__":
    gen_data(img_path=r'D:\dataset\hand\ir_hand\images',label_path=r'D:\dataset\hand\ir_hand\labels')


