# What do the predictions consist in?
For starters, I'm trying to predict at which portion of the screen the user is looking at. Top-left, top-right, center, bottom-right etc.

# Configuring the grid size
To be able to see the predictions, I defined a **grid** which I placed on top of the screen.
To be able to make and document multiple experiments, I made the grid's size configurable.

<center>

| Grid size 2x2 | Grid size 3x3 | Grid size 4x4 |
| :---: | :---: | :---: |
| <img src="https://github.com/sergiuiacob1/iClicker/blob/master/report/images/grid_2_2.png" width="250"/> | <img src="https://github.com/sergiuiacob1/iClicker/blob/master/report/images/grid_3_3.png" width="250"/> | <img src="https://github.com/sergiuiacob1/iClicker/blob/master/report/images/grid_4_4.png" width="250"/> |

</center>

# First architecture

```python
model = Sequential()
model.add(Conv2D(16, kernel_size=(3, 3),
                    input_shape=input_shape))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(ReLU())
model.add(Conv2D(32, kernel_size=(3, 3)))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(ReLU())
model.add(Flatten())
model.add(Dense(128, activation='relu'))
model.add(Dense(Config.grid_size * Config.grid_size, activation='softmax'))
```

The loss used was the Categorical Crossentropy loss and, depending on the grid size, we are trying to predict either `4`, `9` or `16` classes.

# Using extracted faces as data

A first dataset I created consisted in extracted faces from images. I took the image, extracted the face, converted it to grayscale then normalised it.

<img src="https://github.com/sergiuiacob1/iClicker/blob/master/report/images/extract_face_process.png" width="250"/>

Each image was then labeled with a cell number, corresponding to which cell the user was looking on the given grid. We will try to predict that cell number.

## Experiment using corner data

**!!Important!!** For these tests, I only chose data that was close to the corners. That is, I only chose the images that correspond to the corner cells.

## Results
Please note that for the following results, data sets were split into 80% train data and 20% test data.
Each eye was resized to `60px` by `30px` then they were merged horizontally, forming a `120px` by `30px` black and white image.

| Experiment number | Experiment description | Grid size | Dataset size | Epochs | Optimizer | Learning rate | Batch size | Evolution graph | Predicting |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 7 | CNN on extracted faces, each face is 200x200 pixels. Only used corner data. | 2 | 2184 | 50 | Adam | 0.001 | 32 | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/graphs/model_7.png]] | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/gifs/cnn_2_extracted_faces_corner_data.gif]] |
| 8 | CNN on extracted faces, each face is 200x200 pixels. Only used corner data. | 3 | 1247 | 50 | Adam | 0.001 | 32 | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/graphs/model_8.png]] | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/gifs/cnn_3_extracted_faces_corner_data.gif]] |
| 9 | CNN on extracted faces, each face is 200x200 pixels. Only used corner data. | 3 | 711 | 50 | Adam | 0.001 | 32 | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/graphs/model_9.png]] | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/gifs/cnn_4_extracted_faces_corner_data.gif]] |

## Commentary on results
The model from experiment `7` did actually pretty good. When looking at the monitor at the right angle, it can predict fairly well where I'm looking. The test & train accuracies are also pretty good.

Experiments `8` and `9` also had impressive train and test accuracies (over 95%) and low losses. However, they are unusable for predicting.

I think there might be a strong need to diversify the data, because all of the images I used to train the network were taken in the same conditions.
