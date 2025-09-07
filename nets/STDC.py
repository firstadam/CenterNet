import tensorflow as tf
from tensorflow.keras import layers,Sequential

from nets.mobilenetv2 import bottleneck

def STDC(classes=1000,include_top=False,depth_multiplier=0.25):
    def focus(inputs,filters):
        outputs=layers.concatenate([inputs[:,::2,::2,:],inputs[:,1::2,1::2,:],inputs[:,::2,1::2,:],inputs[:,1::2,::2,:]],axis=-1)
        outputs=layers.Conv2D(filters=filters,kernel_size=(3,3),strides=(1,1),padding='same')(outputs)
        outputs=layers.BatchNormalization()(outputs)
        outputs=layers.ReLU()(outputs)
        return outputs
    
    def bottleNeck(inputs,filters,strides):
        outputs=layers.Conv2D(filters=filters*2,kernel_size=(3,3),strides=(1,1),padding='same')(inputs)
        outputs=layers.BatchNormalization()(outputs)
        outputs=layers.ReLU()(outputs)
        outputs=layers.DepthwiseConv2D(kernel_size=(3,3),strides=strides,padding='same')(outputs)
        outputs=layers.BatchNormalization()(outputs)
        outputs=layers.ReLU()(outputs)
        outputs=layers.Conv2D(filters=filters,kernel_size=(3,3),strides=(1,1),padding='same')(outputs)
        outputs=layers.BatchNormalization()(outputs)
        if inputs.shape==outputs.shape:
            return layers.Add()([inputs,outputs])
        else:
            return outputs
    
    def convx(inputs,filters,kernel_size,strides=(1,1)):
        # outputs=layers.Conv2D(filters=filters,kernel_size=kernel_size,strides=strides,padding='same')(inputs)
        # outputs=layers.BatchNormalization()(outputs)
        # outputs=layers.ReLU()(outputs)
        outputs=bottleNeck(inputs=inputs,filters=filters,strides=strides)
        return outputs

    def stdc_module(inputs,filters,strides=(1,1)):
        outputs1=convx(inputs=inputs,filters=filters//2,kernel_size=(1,1))
        outputs2=convx(inputs=outputs1,filters=filters//4,kernel_size=(3,3),strides=strides)
        outputs3=convx(inputs=outputs2,filters=filters//8,kernel_size=(3,3))
        outputs4=convx(inputs=outputs3,filters=filters//8,kernel_size=(3,3))

        if strides==(1,1):
            return layers.Concatenate()([outputs1,outputs2,outputs3,outputs4])
        elif strides==(2,2):
            return layers.Concatenate()([layers.AvgPool2D(pool_size=(3,3),strides=(2,2),padding='same')(outputs1),outputs2,outputs3,outputs4])

    inputs=layers.Input(shape=(None,None,1))

    ConvX1=focus(inputs=inputs,filters=32*depth_multiplier)

    # ConvX1=convx(inputs=inputs,filters=32*depth_multiplier,kernel_size=(3,3),strides=(2,2))

    ConvX2=convx(inputs=ConvX1,filters=64*depth_multiplier,kernel_size=(3,3),strides=(2,2))

    stage3_1=stdc_module(inputs=ConvX2,filters=256*depth_multiplier,strides=(2,2))
    stage3_2=stdc_module(inputs=stage3_1,filters=256*depth_multiplier)

    stage4_1=stdc_module(inputs=stage3_2,filters=512*depth_multiplier,strides=(2,2))
    stage4_2=stdc_module(inputs=stage4_1,filters=512*depth_multiplier)
    
    stage5_1=stdc_module(inputs=stage4_2,filters=1024*depth_multiplier,strides=(2,2))
    stage5_2=stdc_module(inputs=stage5_1,filters=1024*depth_multiplier)

    if include_top:
        ConvX6=convx(inputs=stage5_2,filters=1024*depth_multiplier,kernel_size=(1,1))
        gp=layers.GlobalAveragePooling2D(data_format='channels_last')

        fc1=layers.Dense(units=1024*depth_multiplier)(gp)
        fc2=layers.Dense(units=classes)(fc1)
        
        return tf.keras.models.Model(inputs=inputs,outputs=fc2)
    else:
        return tf.keras.models.Model(inputs=inputs,outputs=[stage3_2,stage4_2,stage5_2])    