import tensorflow as tf
from tensorflow.keras import layers,Sequential
import numpy as np

class conv_bn_relu(tf.keras.Model):
    def __init__(self,filters,kernel_size,strides,padding):
        super().__init__()
        self.cbr=Sequential([
            layers.Conv2D(filters=filters,kernel_size=kernel_size,strides=strides,padding=padding),
            layers.BatchNormalization(),
            layers.ReLU()
        ])
    def call(self, inputs):
        return self.cbr(inputs)

class residual_block(tf.keras.Model):
    def __init__(self,filters,strides):
        super().__init__()
        self.F_x=Sequential([
            layers.Conv2D(filters=filters,kernel_size=(3,3),strides=strides,padding='same'),
            layers.BatchNormalization(),
            layers.Activation('relu'),
            layers.Conv2D(filters=filters,kernel_size=(3,3),strides=strides,padding='same'),
            layers.BatchNormalization(),
            layers.Activation('relu')
        ]) 
    def call(self, inputs):
        f_x_outs=self.F_x(inputs)
        return layers.Add()([f_x_outs,inputs])

class resnet(tf.keras.Model):
    def __init__(self,class_num=10,include_top=True):
        super().__init__()
        self.include_top=include_top

        self.crb1=conv_bn_relu(filters=64,kernel_size=(7,7),strides=(2,2),padding='same')#1/2
        self.pool=layers.MaxPooling2D(pool_size=(3,3),strides=(2,2),padding='same')#1/4

        self.rb1=residual_block(filters=64,strides=(1,1))
        self.rb2=residual_block(filters=64,strides=(1,1))

        self.crb2=conv_bn_relu(filters=128,kernel_size=(3,3),strides=(2,2),padding='same')#1/8
        self.crb3=conv_bn_relu(filters=128,kernel_size=(3,3),strides=(1,1),padding='same')

        self.rb3=residual_block(filters=128,strides=(1,1))

        self.crb4=conv_bn_relu(filters=256,kernel_size=(3,3),strides=(2,2),padding='same')#1/16
        self.crb5=conv_bn_relu(filters=256,kernel_size=(3,3),strides=(1,1),padding='same')

        self.rb4=residual_block(filters=256,strides=(1,1))

        self.crb6=conv_bn_relu(filters=512,kernel_size=(3,3),strides=(2,2),padding='same')#1/32
        self.crb7=conv_bn_relu(filters=512,kernel_size=(3,3),strides=(1,1),padding='same')
        
        self.rb5=residual_block(filters=512,strides=(1,1))
        
        if self.include_top:#初始化的必须要在call中实例化
            self.out=Sequential([
                layers.GlobalAveragePooling2D(data_format='channels_last'),
                layers.Reshape(target_shape=(1,1,512)),
                layers.Dense(units=class_num,activation='softmax')
            ])
    
    def call(self, inputs):
        crb1=self.crb1(inputs)
        pool=self.pool(crb1)
        rb1=self.rb1(pool)
        rb2=self.rb2(rb1)
        crb2=self.crb2(rb2)
        crb3=self.crb3(crb2)
        rb3=self.rb3(crb3)
        crb4=self.crb4(rb3)
        crb5=self.crb5(crb4)
        rb4=self.rb4(crb5)
        crb6=self.crb6(rb4)
        crb7=self.crb7(crb6)
        rb5=self.rb5(crb7)
        if self.include_top:
            out=self.out(rb5)
            return out
        else:
            return pool,rb3,rb4,rb5
