import os
import sys
import sys
import os
sys.path.append(os.path.abspath('.'))
import cv2
import tensorflow as tf
import numpy as np
from nets.CenterNet import centernet,loss
from utils.data_process import gen_data
from utils.configure import *

def train():
    iters=0
    os.environ['CUDA_VISIBLE_DEVICES']='1'
    # os.environ['TF_FORCE_GPU_ALLOW_GROWTH']='true'
    # tf.config.experimental_run_functions_eagerly(True)
    optimizer = tf.keras.optimizers.Adam(lr=1e-4,decay=0.0001,clipnorm=5)
    if FineTune:
        centernet_model=centernet(classes=len(class_dict))
        centernet_model.load_weights(checkpoints_path)
    else:
        centernet_model=centernet(classes=len(class_dict))
    for img_batch,heatmap_batch,offset_batch,wh_batch in gen_data(img_path=img_path,label_path=label_path,img_sz_wh=img_wh,scale=0.25,batch_size=batch_size,enhancementable=True):
        with tf.GradientTape() as tape:
            pre_heatmap,pre_wh,pre_offset=centernet_model(img_batch)
            _heatmap_loss,_offset_loss,_wh_loss=loss(pre_heatmap,heatmap_batch,pre_offset,offset_batch,pre_wh,wh_batch)
            total_loss=_heatmap_loss+10*_offset_loss+100*_wh_loss
        grads=tape.gradient(total_loss,centernet_model.trainable_variables)
        optimizer.apply_gradients(zip(grads,centernet_model.trainable_variables))
        
        print('iters:',iters,'heatmap_loss:',_heatmap_loss.numpy(),'offset_loss:',_offset_loss.numpy(),'wh_loss:',_wh_loss.numpy(),'total_loss:',total_loss.numpy())
        cv2.imshow('gt_heatmap',(heatmap_batch[0,:,:,1]*255).astype(np.uint8))
        cv2.imshow('pre_heatmap',(pre_heatmap[0,:,:,1].numpy()*255).astype(np.uint8))
        cv2.imshow('pre_heatmaps',(tf.reduce_sum(pre_heatmap[0],axis=-1).numpy()*255).astype(np.uint8))
        cv2.imshow('gt_heatmaps',(tf.reduce_sum(heatmap_batch[0],axis=-1).numpy()*255).astype(np.uint8))
        cv2.waitKey(1)
        iters+=1
        if iters%save_interval ==0:
            centernet_model.save_weights(checkpoints_path)
            centernet_model.save(pb_model_path,save_format='tf')

if __name__ == "__main__":
    train()