import sys
import os
sys.path.append(os.path.abspath('.'))
import tensorflow as tf
from tensorflow.keras import layers,Sequential
import numpy as np
import cv2
import os
import random
from utils.configure import *

def random_padding(img,dst_sz):
    img_h,img_w=img.shape[0],img.shape[1]
    x_offset=int(dst_sz[0]*img_h/dst_sz[1]-img_w) if dst_sz[0]*img_h/dst_sz[1]-img_w>=0 else 0 
    y_offset=int(dst_sz[1]*img_w/dst_sz[0]-img_h) if dst_sz[0]*img_h/dst_sz[1]-img_w<0 else 0
    up_offset=random.randint(0,y_offset)
    down_offset=y_offset-up_offset
    left_offset=random.randint(0,x_offset)
    right_offset=x_offset-left_offset
    if len(img.shape)==2:
        img = np.pad(img, pad_width=[(up_offset, down_offset), (left_offset, right_offset)], mode='constant', constant_values=random.randint(0,255))
    elif len(img.shape)==3:
        img = np.pad(img, pad_width=[(up_offset, down_offset), (left_offset, right_offset),(0,0)], mode='constant', constant_values=random.randint(0,255))
    else:
        raise ValueError
    x_ratio=dst_sz[0]/img.shape[1]
    y_ratio=dst_sz[1]/img.shape[0]
    img=cv2.resize(img,tuple(dst_sz))
    return img,up_offset,down_offset,left_offset,right_offset,x_ratio,y_ratio

def predict(img_path,model):
    cap=cv2.VideoCapture(img_path)
    while cap.isOpened():
        ret, frame = cap.read()
        if frame is None:
            continue
        # img=cv2.imread(img_path,0)
        img=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        img_padding,up_offset,down_offset,left_offset,right_offset,x_ratio,y_ratio=random_padding(img,dst_sz=img_wh)
        img_padding_f=img_padding.astype(np.float32)
        img_padding_f-=127.5
        img_padding_f/=127.5
        img_padding_f=np.expand_dims(img_padding_f,axis=-1)
        img_padding_f=np.expand_dims(img_padding_f,axis=0)
        heatmap_t,wh_t,offset_t=model(img_padding_f)
        
        scale_ratio=4
        
        # heatmap_t=layers.UpSampling2D(size=(scale_ratio,scale_ratio),interpolation='bilinear')(heatmap)
        # wh_t=layers.UpSampling2D(size=(scale_ratio,scale_ratio),interpolation='bilinear')(wh)*tf.cast(img_wh[0],dtype=heatmap.dtype)
        # offset_t=layers.UpSampling2D(size=(scale_ratio,scale_ratio),interpolation='bilinear')(offset)*tf.cast(scale_ratio,dtype=heatmap.dtype)
        
        # filter=np.expand_dims(np.tile(np.expand_dims(np.array([[0,0,0],[0,1,0],[0,0,0]],np.float32),axis=-1),[1,1,heatmap_t.shape[-1]]),axis=-1)
        # # filter=np.array([[0,0,0],[0,1,0],[0,0,0]],np.float32).reshape([3,3,heatmap_t.shape[-1],1])
        # hm_center_t=tf.nn.depthwise_conv2d(input=heatmap_t,filter=filter,strides=(1,1,1,1),padding='SAME')
        # max_pool=tf.nn.max_pool(input=heatmap_t,ksize=(3,3),strides=(1,1),padding='SAME')
        # hm_center=tf.where(hm_center_t==max_pool,hm_center_t,0)
        
        hm=np.squeeze(heatmap_t.numpy())
        wh=np.squeeze(wh_t.numpy())
        offset=np.squeeze(offset_t.numpy())
        
        for i in range(1,hm.shape[-3]-1):
            for j in range(1,hm.shape[-2]-1):
                for k in range(2):
                    if hm[i][j][k]>0.5:
                        if hm[i][j][k]==max(hm[i][j][k],hm[i-1][j-1][k],hm[i][j-1][k],hm[i+1][j-1][k],hm[i-1][j][k],hm[i+1][j][k],hm[i-1][j+1][k],hm[i][j+1][k],hm[i+1][j+1][k]):
                            # print(hm[i][j][k],hm[i-1][j-1][k],hm[i][j-1][k],hm[i+1][j-1][k],hm[i-1][j][k],hm[i+1][j][k],hm[i-1][j+1][k],hm[i][j+1][k],hm[i+1][j+1][k])
                            y=i*scale_ratio/x_ratio-up_offset
                            x=j*scale_ratio/y_ratio-left_offset
                            
                            offset_x=offset[i][j][0]*scale_ratio/x_ratio
                            offset_y=offset[i][j][1]*scale_ratio/y_ratio
                            if k==0:
                                w=wh[i][j][0]*img_wh[0]/x_ratio
                                h=wh[i][j][1]*img_wh[1]/y_ratio
                                
                                x1=int(x+offset_x-w//2)
                                y1=int(y+offset_y-h//2)
                                x2=int(x+offset_x+w//2)
                                y2=int(y+offset_y+h//2)
                                cv2.rectangle(img,(x1,y1),(x2,y2),(255))
                                cv2.putText(img,class_dict[0],(x1,y1),cv2.FONT_HERSHEY_SIMPLEX,1,(255))
                            else:
                                cv2.circle(img,(int(x+offset_x),int(y+offset_y)),1,(255))
        cv2.imshow('test',img)
        cv2.waitKey(1)               
                    
        
    # out_idxs=np.argsort(-outs[:,1],axis=-1)
    # out_idxs=out_idxs[:100]
    # for t in range(100):
    #     i=out_idxs[t]
    #     classification=class_dict[int(outs[i][0])]
    #     score=outs[i][1]
    #     x=outs[i][2]/x_ratio-left_offset
    #     y=outs[i][3]/y_ratio-up_offset
    #     w=outs[i][4]/x_ratio
    #     h=outs[i][5]/y_ratio
    #     offset_x=outs[i][6]/x_ratio
    #     offset_y=outs[i][7]/y_ratio

    #     if score>=0.4:
    #         x1=int(x+offset_x-w//2)
    #         y1=int(y+offset_y-h//2)
    #         x2=int(x+offset_x+w//2)
    #         y2=int(y+offset_y+h//2)
    #         cv2.rectangle(img,(x1,y1),(x2,y2),(255))
    #         cv2.putText(img,str(classification),(x1,y1),cv2.FONT_HERSHEY_SIMPLEX,1,(255))


if __name__=='__main__':
    os.environ['CUDA_VISIBLE_DEVICES']='0,1'
    img_path='./test_imgs'
    model_path='./model_files/pb_model_416_416'
    model=tf.keras.models.load_model(model_path)
    file_path='../ir_test.avi'
    # files=os.listdir(img_path)
    # for file in files:
    #     file_path=img_path+'/'+file
    predict(file_path,model)


    
