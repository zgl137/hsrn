import numpy as np
import math

def getIou(boxA, boxB):
    # boxA = [int(x) for x in boxA]
    # boxB = [int(x) for x in boxB]

    Ax = (boxA[0] + boxA[2]) / 2
    Ay = (boxA[1] + boxA[3]) / 2
    Bx = (boxB[0] + boxB[2]) / 2
    By = (boxB[1] + boxB[3]) / 2

    distance = math.sqrt((Bx - Ax) ** 2 + (By - Ay) ** 2)

    widthA, heightA = boxA[2] - boxA[0], boxA[3] - boxA[1]

    widthB, heightB = boxB[2] - boxB[0], boxB[3] - boxB[1]
    max_dimension = max(max(widthA, heightA), max(widthB, heightB))

    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interArea = max(0, xB - xA) * max(0, yB - yA)

    boxAArea = (boxA[0] - boxA[2]) * (boxA[1] - boxA[3])
    boxBArea = (boxB[0] - boxB[2]) * (boxB[1] - boxB[3])

    iou = interArea / float(boxAArea + boxBArea - interArea)
    distance_weight = distance / float(max_dimension)


    return [distance_weight, iou]

url = '../../data'

#dataset = ['f30k_precomp/', 'coco_precomp/']
dataset = ['/coco_precomp/']
#set2 = ['train','dev','test']
set2 = ['train']
name = '_ims_bbx.npy'
savename = '_IOU_4.npy'

for i in dataset:
    for j in set2:
        bboxfull = np.load(url+i+j+name)
        size = len(bboxfull)
        print(size)
        Iou = np.zeros((size, 36, 36), dtype=object)

        for k in range(size):
            #print(k)
            bboxes = bboxfull[k]

            for a in range(36):
                for b in range(36):
                    Iou[k, a, b] = tuple(getIou(bboxes[a], bboxes[b]))
        np.save(url+i+j+savename, Iou)
