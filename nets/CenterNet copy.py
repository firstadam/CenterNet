import tensorflow as tf
from tensorflow.keras import layers,Sequential,backend
import numpy as np
from nets.resnet import resnet
from nets.mobilenetv2 import mobileNet_v2
from nets.STDC import STDC
from utils.configure import img_wh    
    
class upsample(tf.keras.Model):
    def __init__(self,filters,kernel_size=(3,3),strides=(2,2),padding='same'):
        super().__init__()
        self.conv=Sequential([
            layers.Conv2DTranspose(filters=filters,kernel_size=kernel_size,strides=strides,padding=padding),
            layers.BatchNormalization(),
            layers.ReLU(6.)
            # layers.UpSampling2D(size=(2,2),interpolation='bilinear')
        ])
    def call(self, inputs):
        return self.conv(inputs)

class conv_bn_relu(tf.keras.Model):
    def __init__(self, filters):
        super(conv_bn_relu,self).__init__()
        self.conv=Sequential([
            layers.Conv2D(filters=filters,kernel_size=(1,1),strides=(1,1),padding='same'),
            layers.BatchNormalization(),
            layers.ReLU(6.),
            layers.DepthwiseConv2D(kernel_size=(3,3),strides=(1,1),padding='same'),
            layers.BatchNormalization(),
            layers.ReLU(6.)
        ])
    def call(self,inputs):
        return self.conv(inputs)

class CenterNet(tf.keras.Model):
    def __init__(self,backbone_name,class_num,trainable=True):
        super().__init__()
        self.trainable=trainable
        self.backbone_name=backbone_name
        if backbone_name=='resnet':
            self.backbone=resnet(include_top=False)
            self.filter_list=[64,128,256,512]
        elif backbone_name=='mobilenetv2':
            self.mbv2=mobileNet_v2(input_shape=(None,None,1),include_top=False)
            self.backbone=tf.keras.models.Model(inputs=self.mbv2.input,
                    outputs=[self.mbv2.get_layer(name=n).output for n in ['bottleneck_1_2','bottleneck_2_2','bottleneck_4_2','bottleneck_6_0']])
            self.filter_list=[24,32,96,320]
        else:
            raise ValueError
        self.up1=upsample(filters=self.filter_list[0])
        self.up2=upsample(filters=self.filter_list[1])
        self.up3=upsample(filters=self.filter_list[2])
        
        self.cbr1=conv_bn_relu(filters=self.filter_list[0])
        self.cbr2=conv_bn_relu(filters=self.filter_list[1])
        self.cbr3=conv_bn_relu(filters=self.filter_list[2])
        self.cbr4=conv_bn_relu(filters=self.filter_list[3])
        
        self.heatmap=Sequential([
            layers.Conv2D(filters=64,kernel_size=(3,3),strides=(1,1),padding='same'),
            layers.BatchNormalization(),
            layers.ReLU(6.),
            layers.Conv2D(filters=class_num,kernel_size=(1,1),strides=(1,1),padding='same',activation='sigmoid')
        ]) 
        self.offset=Sequential([
            layers.Conv2D(filters=64,kernel_size=(3,3),strides=(1,1),padding='same'),
            layers.BatchNormalization(),
            layers.ReLU(6.),
            layers.Conv2D(filters=2,kernel_size=(1,1),strides=(1,1),padding='same',activation='sigmoid')
        ]) 
        self.wh=Sequential([
            layers.Conv2D(filters=64,kernel_size=(3,3),strides=(1,1),padding='same'),
            layers.BatchNormalization(),
            layers.ReLU(6.),
            layers.Conv2D(filters=2,kernel_size=(1,1),strides=(1,1),padding='same',activation='sigmoid')
        ]) 
    
    def call(self,inputs):
        res1,res2,res3,res4=self.backbone(inputs)

        res3=layers.Add()([res3,self.up3(res4)])
        res2=layers.Add()([res2,self.up2(res3)])
        res1=layers.Add()([res1,self.up1(res2)])

        cat4=layers.UpSampling2D(size=(8,8))(self.cbr4(res4))
        cat3=layers.UpSampling2D(size=(4,4))(self.cbr3(res3))
        cat2=layers.UpSampling2D(size=(2,2))(self.cbr2(res2))
        cat1=self.cbr1(res1)

        cat=layers.Concatenate(axis=-1)([cat4,cat3,cat2,cat1])
        heatmap=self.heatmap(cat)
        offset=self.offset(cat)
        wh=self.wh(cat)

        if self.trainable:
            return heatmap,offset,wh
        else:
            scale=4
            heatmap_max=layers.MaxPool2D(pool_size=(3,3),strides=(1,1),padding='same')(heatmap)
            heatmap_center_max=tf.where(heatmap_max==heatmap,heatmap_max,0)
            heatmap_center_max_idxs=tf.expand_dims(tf.argmax(heatmap_center_max,axis=-1),axis=-1) 
            heatmap_center_max_idxs=tf.cast(heatmap_center_max_idxs,dtype=tf.float32)
            heatmap_center_max_values=tf.expand_dims(tf.sort(heatmap_center_max,axis=-1,direction='DESCENDING')[:,:,:,0],axis=-1)
            x=tf.reshape(tf.range(tf.shape(heatmap_max)[1]*tf.shape(heatmap_max)[2],dtype=tf.int32),shape=(tf.shape(heatmap_max)[1],tf.shape(heatmap_max)[2]))%tf.shape(heatmap_max)[1]
            y=tf.transpose(x)
            x=tf.expand_dims(x,axis=0)
            x=tf.expand_dims(x,axis=-1)
            y=tf.expand_dims(y,axis=0)
            y=tf.expand_dims(y,axis=-1)
            x=tf.tile(x,[tf.shape(heatmap_max)[0],1,1,1])
            y=tf.tile(y,[tf.shape(heatmap_max)[0],1,1,1])
            x=tf.cast(x,dtype=tf.float32)*scale
            y=tf.cast(y,dtype=tf.float32)*scale
            w=tf.expand_dims(wh[:,:,:,0],axis=-1)
            h=tf.expand_dims(wh[:,:,:,1],axis=-1)
            w=tf.where(heatmap_center_max_values>0,w,0)*tf.cast(tf.shape(heatmap_max)[2]*scale,dtype=tf.float32)
            h=tf.where(heatmap_center_max_values>0,h,0)*tf.cast(tf.shape(heatmap_max)[1]*scale,dtype=tf.float32)
            offset_x=tf.expand_dims(offset[:,:,:,0],axis=-1)
            offset_y=tf.expand_dims(offset[:,:,:,1],axis=-1)
            offset_x=tf.where(heatmap_center_max_values>0,offset_x,0)*scale
            offset_y=tf.where(heatmap_center_max_values>0,offset_y,0)*scale
            
            cat=tf.concat([heatmap_center_max_idxs,heatmap_center_max_values,x,y,w,h,offset_x,offset_y],axis=-1)
            cat_reshape=tf.reshape(cat,shape=[tf.shape(cat)[0],tf.shape(cat)[1]*tf.shape(cat)[2],tf.shape(cat)[3]])
            return cat_reshape

def loss(pre_heatmap,gt_heatmap,pre_offset,gt_offset,pre_wh,gt_wh):
    mask=tf.where(gt_heatmap>=1.0,1,0)
    N=tf.reduce_sum(mask)
    # pre_heatmap=tf.clip_by_value(t=pre_heatmap,clip_value_min=1e-4,clip_value_max=1.0-1e-4)
    hm_loss=tf.where(gt_heatmap>=1.0,-tf.math.pow(1-pre_heatmap,2)*tf.math.log(pre_heatmap+1e-6),-tf.math.pow(1-gt_heatmap,4)*tf.math.pow(pre_heatmap,2)*tf.math.log(1-pre_heatmap+1e-6))
    hm_loss=tf.reduce_sum(hm_loss)/tf.cast(N,tf.float32)
    
    # pre_offset=tf.clip_by_value(t=pre_offset,clip_value_min=1e-5,clip_value_max=1.0-1e-5)
    offset_loss=tf.where(gt_wh>0,tf.math.abs(pre_offset-gt_offset),0)
    offset_loss=tf.reduce_sum(offset_loss)/tf.cast(2*N,tf.float32)

    # pre_wh=tf.clip_by_value(t=pre_wh,clip_value_min=1e-5,clip_value_max=1.0-1e-5)
    wh_loss=tf.where(gt_wh>0,tf.math.abs(pre_wh-gt_wh),0)
    wh_loss=tf.reduce_sum(wh_loss)/tf.cast(2*N,tf.float32)
    return hm_loss,offset_loss,wh_loss


