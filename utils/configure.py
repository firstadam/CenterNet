import os

img_wh=[320,320]

class_dict=['hand','fingertip']


img_path=r'D:\dataset\hand\ir_hand\images'

label_path=r'D:\dataset\hand\ir_hand\labels'

# img_path='/media/adam/dataset/hand/ir_hand/images'

# label_path='/media/adam/dataset/hand/ir_hand/labels'

batch_size=16

save_interval=1000

FineTune=True

resolution=str(img_wh[0])+'_'+str(img_wh[1])
checkpoints_path='model_files/chechpoints_'+resolution+'/CenterNet'
pb_model_path='model_files/pb_model_'+resolution
if not os.path.exists(checkpoints_path):
    os.makedirs(checkpoints_path)
if not os.path.exists(pb_model_path):
    os.makedirs(pb_model_path)