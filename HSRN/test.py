import os
from lib import evaluation

os.environ["CUDA_VISIBLE_DEVICES"] = "1"


## for heuristic_strategy, note that you should set the flag varibale 'heuristic_strategy'  in line 44 of ves.py as True
# RUN_PATH = "../checkpoint_heuristic_flickr30k_bert.tar"


## for adaptive_strategy, note that you should set the flag varibale 'heuristic_strategy'  in line 44 of ves.py as False
RUN_PATH = "../checkpoint_adaptive_flickr30k_bert.tar"



if __name__ == '__main__':
    RUN_PATH = "../checkpoint_adaptive_flickr30k_bert.tar"

    DATA_PATH = "../Flickr30K/"
    # MSCOCO
    #evalrank_ensemble("./ckpt/coco_BiGRU/checkpoint_SAF_best.pth.tar",
                      #"./ckpt/coco_BiGRU/checkpoint_SGR_best.pth.tar",
             #data_path='../../data', split="test", fold5=False)    36  30  35
    evaluation.evalrank_ensemble("/data/ganlongzhou/lab/ganlongzhou/HSRN/bestpoint/saf_checkpoint_17.pth.tar",
    "/data/ganlongzhou/lab/ganlongzhou/HSRN/bestpoint/sgr_checkpoint_18.pth.tar",
    data_path='/data/dataset/', split="testall", fold5=True)
