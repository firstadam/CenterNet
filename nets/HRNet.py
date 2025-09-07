from linecache import lazycache
import tensorflow as tf
from tensorflow.keras import layers,Sequential,backend
import numpy as np


def HRNet(classes,depth_multiplier=1):
    def focus(inputs,filters):
        outputs=layers.concatenate([inputs[:,::2,::2,:],inputs[:,1::2,1::2,:],inputs[:,::2,1::2,:],inputs[:,1::2,::2,:]],axis=-1)
        outputs=layers.Conv2D(filters=filters,kernel_size=(3,3),strides=(1,1),padding='same')(outputs)
        outputs=layers.BatchNormalization()(outputs)
        outputs=layers.ReLU()(outputs)
        return outputs
    
    def BottleNeck(inputs,filters):
        outputs=layers.Conv2D(filters=filters//4,kernel_size=(1,1),strides=(1,1),padding='same')(inputs)
        outputs=layers.BatchNormalization()(outputs)
        outputs=layers.ReLU()(outputs)
        outputs=layers.DepthwiseConv2D(kernel_size=(3,3),strides=(1,1),padding='same')(outputs)
        outputs=layers.BatchNormalization()(outputs)
        outputs=layers.ReLU()(outputs)
        outputs=layers.Conv2D(filters=filters,kernel_size=(1,1),strides=(1,1),padding='same')(outputs)
        if inputs.shape[-1]==outputs.shape[-1]:
            outputs=layers.Add()([inputs,outputs])
        outputs=layers.BatchNormalization()(outputs)
        outputs=layers.ReLU()(outputs)
        return outputs
    
    def BasicBlock(inputs,filters):
        outputs=layers.Conv2D(filters=filters,kernel_size=(3,3),strides=(1,1),padding='same')(inputs)
        outputs=layers.BatchNormalization()(outputs)
        outputs=layers.ReLU()(outputs)
        outputs=layers.Conv2D(filters=filters,kernel_size=(3,3),strides=(1,1),padding='same')(outputs)
        if inputs.shape[-1]==outputs.shape[-1]: 
            outputs=layers.Add()([inputs,outputs])
        outputs=layers.BatchNormalization()(outputs)
        outputs=layers.ReLU()(outputs)
        return outputs
    
    def conv_bn_relu(inputs,filters,kernel_size,strides):
        outputs=layers.Conv2D(filters=filters,kernel_size=kernel_size,strides=strides,padding='same')(inputs)
        outputs=layers.BatchNormalization()(outputs)
        outputs=layers.ReLU()(outputs)
        return outputs
    
    def stage(inputs,filters,stage_index,block_num):
        outputs=inputs
        for i in range(block_num):
            if stage_index==1:
                outputs=BottleNeck(inputs=outputs,filters=filters)
            else:
                outputs=BasicBlock(inputs=outputs,filters=filters)
        return outputs
    
    def transition_fuse(inputs,stage_index):
        def up(inputs,filters,num=1):
            outputs=inputs
            for i in range(num,0,-1):
                outputs=layers.Conv2D(filters=filters*i,kernel_size=(1,1),strides=(1,1),padding='same')(inputs)
                outputs=layers.BatchNormalization()(outputs)
                outputs=layers.UpSampling2D(size=(2,2),interpolation='bilinear')(outputs)
            return outputs
        def down(inputs,filters,num=1):
            outputs=inputs
            for i in range(num,0,-1):
                outputs=layers.Conv2D(filters=filters//i,kernel_size=(3,3),strides=(2,2),padding='same')(inputs)
                outputs=layers.BatchNormalization()(outputs)
            return outputs
            
        if stage_index==1:
            return inputs,down(inputs=inputs,filters=inputs.shape[-1]*2)
        if stage_index==2:
            inputs_1,inputs_2=inputs
            outputs_1=layers.Add()([up(inputs=inputs_2,filters=inputs_1.shape[-1]),inputs_1])
            outputs_2=layers.Add()([down(inputs=inputs_1,filters=inputs_2.shape[-1]),inputs_2])
            outputs_3=layers.Add()([down(inputs=inputs_1,filters=inputs_1.shape[-1]*4,num=2),down(inputs=inputs_2,filters=inputs_2.shape[-1]*2)])
            return outputs_1,outputs_2,outputs_3
        if stage_index==3:
            inputs_1,inputs_2,inputs_3=inputs
            outputs_1=layers.Add()([up(inputs=inputs_2,filters=inputs_1.shape[-1]),up(inputs=inputs_3,filters=inputs_1.shape[-1],num=2),inputs_1])
            outputs_2=layers.Add()([up(inputs=inputs_3,filters=inputs_1.shape[-1]),down(inputs=inputs_1,filters=inputs_2.shape[-1]),inputs_2])
            outputs_3=layers.Add()([down(inputs=inputs_1,filters=inputs_3.shape[-1],num=2),down(inputs=inputs_2,filters=inputs_3.shape[-1]),inputs_3])
            outputs_4=layers.Add()([down(inputs=inputs_1,filters=inputs_3.shape[-1]*2,num=3),down(inputs=inputs_2,filters=inputs_3.shape[-1]*2,num=2),\
                down(inputs=inputs_3,filters=inputs_3.shape[-1]*2)])
            return outputs_1,outputs_2,outputs_3,outputs_4
        if stage_index==4:
            inputs_1,inputs_2,inputs_3,inputs_4=inputs
            outputs_1=layers.Add()([up(inputs=inputs_2,filters=inputs_1.shape[-1]),up(inputs=inputs_3,filters=inputs_1.shape[-1],num=2),\
                up(inputs=inputs_4,filters=inputs_1.shape[-1],num=3),inputs_1])
            outputs_2=layers.Add()([up(inputs=inputs_3,filters=inputs_1.shape[-1]),up(inputs=inputs_4,filters=inputs_1.shape[-1],num=2),\
                down(inputs=inputs_1,filters=inputs_2.shape[-1]),inputs_2])
            outputs_3=layers.Add()([down(inputs=inputs_1,filters=inputs_3.shape[-1],num=2),down(inputs=inputs_2,filters=inputs_3.shape[-1]),\
                up(inputs=inputs_4,filters=inputs_1.shape[-1]),inputs_3])
            outputs_4=layers.Add()([down(inputs=inputs_1,filters=inputs_4.shape[-1],num=3),down(inputs=inputs_2,filters=inputs_4.shape[-1],num=2),\
                down(inputs=inputs_3,filters=inputs_4.shape[-1]),inputs_4])
            return outputs_1,outputs_2,outputs_3,outputs_4
    def detection_head(inputs):
        classification=layers.Conv2D(filters=classes,kernel_size=(1,1),strides=(1,1),padding='same')(inputs)
        center_ness=layers.Conv2D(filters=1,kernel_size=(1,1),strides=(1,1),padding='same')(inputs)
        regression=layers.Conv2D(filters=4,kernel_size=(1,1),strides=(1,1),padding='same')(inputs)

        return classification,center_ness,regression
    def keyPoints_head(inputs):
        keypts=layers.Conv2D(filters=1,kernel_size=(1,1),strides=(1,1),padding='same')(inputs)
        
        return keypts
              
    
    inputs=layers.Input(shape=(None,None,1))
    
    outputs=focus(inputs=inputs,filters=32*depth_multiplier)

    outputs=conv_bn_relu(inputs=outputs,filters=32,kernel_size=(3,3),strides=(1,1))
    
    stage_1=stage(inputs=outputs,filters=outputs.shape[-1],stage_index=1,block_num=4)
    stage_1_outputs_1,stage_1_outputs_2=transition_fuse(inputs=stage_1,stage_index=1)
    
    stage_2_1=stage(inputs=stage_1_outputs_1,filters=stage_1_outputs_1.shape[-1],stage_index=2,block_num=4)
    stage_2_2=stage(inputs=stage_1_outputs_2,filters=stage_1_outputs_2.shape[-1],stage_index=2,block_num=4)
    stage_2_outputs_1,stage_2_outputs_2,stage_2_outputs_3=transition_fuse(inputs=[stage_2_1,stage_2_2],stage_index=2)
    
    stage_3_1=stage(inputs=stage_2_outputs_1,filters=stage_2_outputs_1.shape[-1],stage_index=3,block_num=4)
    stage_3_2=stage(inputs=stage_2_outputs_2,filters=stage_2_outputs_2.shape[-1],stage_index=3,block_num=4)
    stage_3_3=stage(inputs=stage_2_outputs_3,filters=stage_2_outputs_3.shape[-1],stage_index=3,block_num=4)
    stage_3_outputs_1,stage_3_outputs_2,stage_3_outputs_3,stage_3_outputs_4=transition_fuse(inputs=[stage_3_1,stage_3_2,stage_3_3],stage_index=3)
    
    stage_4_1=stage(inputs=stage_3_outputs_1,filters=stage_3_outputs_1.shape[-1],stage_index=4,block_num=4)
    stage_4_2=stage(inputs=stage_3_outputs_2,filters=stage_3_outputs_2.shape[-1],stage_index=4,block_num=4)
    stage_4_3=stage(inputs=stage_3_outputs_3,filters=stage_3_outputs_3.shape[-1],stage_index=4,block_num=4)
    stage_4_4=stage(inputs=stage_3_outputs_4,filters=stage_3_outputs_4.shape[-1],stage_index=4,block_num=4)
    stage_4_outputs_1,stage_4_outputs_2,stage_4_outputs_3,stage_4_outputs_4=transition_fuse(inputs=[stage_4_1,stage_4_2,stage_4_3,stage_4_4],stage_index=3)
    
    outputs=layers.Concatenate(axis=-1)([stage_4_outputs_1,layers.UpSampling2D(size=(2,2),interpolation='bilinear')(stage_4_outputs_2),\
                                layers.UpSampling2D(size=(4,4),interpolation='bilinear')(stage_4_outputs_3),
                                layers.UpSampling2D(size=(8,8),interpolation='bilinear')(stage_4_outputs_4)]) 
    
    return tf.keras.models.Model(inputs=inputs,outputs=[stage_4_outputs_1,stage_4_outputs_2,stage_4_outputs_3,stage_4_outputs_4])    