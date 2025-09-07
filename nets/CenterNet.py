import tensorflow as tf
from tensorflow.keras import layers,Sequential,backend
import numpy as np
from nets.resnet import resnet
from nets.mobilenetv2 import mobileNet_v2
from nets.STDC import STDC
from utils.configure import img_wh

def centernet(classes,trainable=False):
    def bottleNeck(inputs,filters):
        outputs=layers.Conv2D(filters=filters*2,kernel_size=(3,3),strides=(1,1),padding='same')(inputs)
        outputs=layers.BatchNormalization()(outputs)
        outputs=layers.ReLU()(outputs)
        outputs=layers.DepthwiseConv2D(kernel_size=(3,3),strides=(1,1),padding='same')(outputs)
        outputs=layers.BatchNormalization()(outputs)
        outputs=layers.ReLU()(outputs)
        outputs=layers.Conv2D(filters=filters,kernel_size=(3,3),strides=(1,1),padding='same')(outputs)
        outputs=layers.BatchNormalization()(outputs)
        if inputs.shape==outputs.shape:
            return layers.Add()([inputs,outputs])
        else:
            return outputs
        
    def dconv(inputs,filters):
        outputs=layers.Conv2DTranspose(filters=filters,kernel_size=(3,3),strides=(2,2),padding='same')(inputs)
        outputs=layers.BatchNormalization()(outputs)
        outputs=layers.ReLU()(outputs)
    
        return outputs
    
    def heat_map(inputs):
        outputs=bottleNeck(inputs=inputs,filters=inputs.shape[-1])
        outputs=layers.Conv2D(filters=classes,kernel_size=(1,1),strides=(1,1),padding='same',activation='sigmoid')(outputs)
        
        return outputs
    
    def wh_reg(inputs):
        outputs=bottleNeck(inputs=inputs,filters=inputs.shape[-1])
        outputs=layers.Conv2D(filters=2,kernel_size=(1,1),strides=(1,1),padding='same',activation='sigmoid')(outputs)
        
        return outputs
    
    def center_offset(inputs):
        outputs=bottleNeck(inputs=inputs,filters=inputs.shape[-1])
        outputs=layers.Conv2D(filters=2,kernel_size=(1,1),strides=(1,1),padding='same',activation='sigmoid')(outputs)
        
        return outputs
        
    inputs=layers.Input(shape=[img_wh[1],img_wh[0],1])

    stage3,stage4,stage5=STDC()(inputs)
    merge=dconv(inputs=layers.Add()([stage3,dconv(inputs=layers.Add()([stage4,dconv(inputs=stage5,filters=stage4.shape[-1])]),filters=stage3.shape[-1])]),filters=stage3.shape[-1])
    
    heatmap=heat_map(inputs=merge)
    wh=wh_reg(inputs=merge)
    offset=center_offset(inputs=merge)
    
    # if not trainable:
    #     scale_ratio=inputs.shape[-2]//heatmap.shape[-2]
        
    #     heatmap_t=layers.UpSampling2D(size=(scale_ratio,scale_ratio),interpolation='bilinear')(heatmap)
    #     wh_t=layers.UpSampling2D(size=(scale_ratio,scale_ratio),interpolation='bilinear')(wh)*tf.cast(scale_ratio,dtype=heatmap.dtype)
    #     offset_t=layers.UpSampling2D(size=(scale_ratio,scale_ratio),interpolation='bilinear')(offset)*tf.cast(scale_ratio,dtype=heatmap.dtype)
        
    #     filter=tf.constant([[0,0,0],[0,1,0],[0,0,0]],tf.float32).reshape([3,3,heatmap_t.shape[-1],1])
    #     hm_center_t=tf.nn.depthwise_conv2d(input=heatmap_t,filter=filter,strides=(1,1),padding='SAME')
    #     max_pool=tf.nn.max_pool(input=heatmap,ksize=(3,3),strides=(1,1),padding='SAME')
    #     hm_center=tf.where(hm_center_t==max_pool,hm_center,0)
        
    #     # output=layers.concatenate(inputs=[hm_center,wh_t,offset_t],axis=-1)
        
    #     return tf.keras.models.Model(inputs=inputs,outputs=[hm_center,wh_t,offset_t])
        
    
    return tf.keras.models.Model(inputs=inputs,outputs=[heatmap,wh,offset])

def loss(pre_heatmap,gt_heatmap,pre_offset,gt_offset,pre_wh,gt_wh):
    mask=tf.where(gt_heatmap>=1.0,1,0)
    N=tf.reduce_sum(mask)+1
    hm_loss=tf.where(gt_heatmap>=1.0,-tf.math.pow(1-pre_heatmap,2)*tf.math.log(pre_heatmap+1e-6),-tf.math.pow(1-gt_heatmap,4)*tf.math.pow(pre_heatmap,2)*tf.math.log(1-pre_heatmap+1e-6))
    hm_loss=tf.reduce_sum(hm_loss)/tf.cast(N,tf.float32)
    
    offset_loss=tf.where(gt_wh>0,tf.math.abs(pre_offset-gt_offset),0)
    offset_loss=tf.reduce_sum(offset_loss)/tf.cast(2*N,tf.float32)

    wh_loss=tf.where(gt_wh>0,tf.math.abs(pre_wh-gt_wh),0)
    wh_loss=tf.reduce_sum(wh_loss)/tf.cast(2*N,tf.float32)
    
    return hm_loss,offset_loss,wh_loss


