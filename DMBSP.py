from Sub_Functions.Structural_pattern import StructuralPattern
from keras.applications import ResNet101
from keras.applications.resnet import preprocess_input
from keras import Model
import numpy as np
import cv2

model = ResNet101(include_top=False, weights="imagenet")
feat_1 = Model(inputs= model.input, outputs=model.layers[1].output)
feat2 = Model(inputs=model.input , outputs=model.layers[2].output)
feat3 = Model(inputs =model.input , outputs =model.layers[3].output)

print("hello")

def Deep_Multilevel_Batch_based_SP(img):

    img = cv2.imread(img)
    img = cv2.resize(img, dsize=(224,224))
    img= np.expand_dims(img,axis=0)
    img = preprocess_input(img)
    feature1 = feat_1.predict(img)
    feature2= feat2.predict(img)
    feature3 = feat3.predict(img)
    output1 = np.squeeze(feature1)
    output2 = np.squeeze(feature2)
    output3 = np.squeeze(feature3)


    channel1 = output1[:,:,2]
    channel2 = output2[:,:,2]
    channel3 = output3[:,:,2]

    resized_channel1= np.resize(channel1, (112,112))
    mean_image = np.mean([resized_channel1,channel2,  channel3],axis=0)

    height, width = mean_image.shape[0],mean_image.shape[1]

    # print("jkhj")
    for i in range(height-2):
        for j in range(width-2):
            x = mean_image[]


Deep_Multilevel_Batch_based_SP("../Dataset/AFDB_masked_face_dataset/AFDB_masked_face_dataset/aidai/0_0_0.jpg")