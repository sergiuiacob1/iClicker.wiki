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

| Experiment number | Experiment description | Grid size | Dataset size | Epochs | Optimizer | Learning rate | Batch size | Evolution graph | Predicting |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 7 | CNN on extracted faces, each face is 200x200 pixels. Only used corner data. | 2 | 2184 | 50 | Adam | 0.001 | 32 | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/graphs/model_7.png]] | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/gifs/cnn_2_extracted_faces_corner_data.gif]] |
| 8 | CNN on extracted faces, each face is 200x200 pixels. Only used corner data. | 3 | 1247 | 50 | Adam | 0.001 | 32 | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/graphs/model_8.png]] | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/gifs/cnn_3_extracted_faces_corner_data.gif]] |
| 9 | CNN on extracted faces, each face is 200x200 pixels. Only used corner data. | 3 | 711 | 50 | Adam | 0.001 | 32 | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/graphs/model_9.png]] | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/gifs/cnn_4_extracted_faces_corner_data.gif]] |

## Commentary on results
The model from experiment `7` did actually pretty good. When looking at the monitor at the right angle, it can predict fairly well where I'm looking. The test & train accuracies are also pretty good.

Experiments `8` and `9` also had impressive train and test accuracies (over 95%) and low losses. However, they are unusable for predicting.

I think there might be a strong need to diversify the data, because all of the images I used to train the network were taken in the same conditions.

## Experiment using all data

Up next, I want to see if there's a difference if I train the network on the whole data, not just the images for the corner cells.

## Results
Please note that for the following results, data sets were split into 80% train data and 20% test data.
| Experiment number | Experiment description | Grid size | Dataset size | Epochs | Optimizer | Learning rate | Batch size | Evolution graph | Predicting |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 10 | CNN on extracted faces, each face is 200x200 pixels. Used all data. | 3 | 2736 | 50 | Adam | 0.001 | 32 | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/graphs/model_10.png]] | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/gifs/cnn_3_extracted_faces_all_data.gif]] |
| 11 | CNN on extracted faces, each face is 200x200 pixels. Used all data. | 4 | 2736 | 50 | Adam | 0.001 | 32 | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/graphs/model_11.png]] | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/gifs/cnn_4_extracted_faces_all_data.gif]] |

## Commentary on results

Experiment `10` and `11` were very similar and a bit more successful. Scores are good, although there's a sign of slight overfit (the test loss is higher then the train loss). When testing the models "out in the wild", they're able to predict where I'm looking for some areas. It seems like it is sensitive to head movements as well, meaning it doesn't rely only on the eyes when analyzing the face. It's important to notice that this model seemed to do **better** when it was trained on the whole dataset, not just on the "corner" data.



# Using eye strips as training data

For the following experiments, I used "eye strips". I extracted the eyes, took the a rectangular region that contained both of them, expanded the box a little bit to catch more detail, then converted the image to grayscale and normalized it.

Each image was resized to `143px` by `28px` because that was the average size of each extracted strip (they have variable sizes depending on how close I sit to the webcam).

<img src="https://github.com/sergiuiacob1/iClicker/blob/master/report/images/extract_eye_strip_process.png" width="250"/>

Each image was then labeled with a cell number, corresponding to which cell the user was looking on the given grid. We will try to predict that cell number.

## Experiment using corner data

**!!Important!!** For these tests, I only chose data that was close to the corners. That is, I only chose the images that correspond to the corner cells.

## Results
Please note that for the following results, data sets were split into 80% train data and 20% test data.

| Experiment number | Experiment description | Grid size | Dataset size | Epochs | Optimizer | Learning rate | Batch size | Evolution graph | Predicting |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 12 | CNN on eye strip. Only used corner data. | 2 | 2730 | 50 | Adam | 0.001 | 32 | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/graphs/model_12.png]] | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/gifs/cnn_2_eye_strips_corner_data.gif]] |
| 13 | CNN on eye strip. Only used corner data. | 3 | 1247 | 50 | Adam | 0.001 | 32 | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/graphs/model_13.png]] | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/gifs/cnn_3_eye_strips_corner_data.gif]] |
| 14 | CNN on eye strip. Only used corner data. | 4 | 711 | 50 | Adam | 0.001 | 32 | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/graphs/model_14.png]] | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/gifs/cnn_4_eye_strips_corner_data.gif]] |


## Commentary on results
Experiment `12` was great, best one so far. It can predict at which cell I'm looking with no problems, even when I'm further away from the camera.

Experiments `13` and `14`, however, aren't usable. They have good losses and accuracies, but they can't predict where I'm looking.

## Experiment using all data

Now let's see if the same CNN architecture can do better on eye strips when using all data. Will repeat experiments `13` and `14` but including all data, not just "corner" data.

## Results
| Experiment number | Experiment description | Grid size | Dataset size | Epochs | Optimizer | Learning rate | Batch size | Evolution graph | Predicting |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 15 | CNN on eye strip. Used all data. | 3 | 2736 | 50 | Adam | 0.001 | 32 | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/graphs/model_15.png]] | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/gifs/cnn_3_eye_strips_all_data.gif]] |
| 16 | CNN on eye strip. Used all data. | 4 | 2736 | 50 | Adam | 0.001 | 32 | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/graphs/model_16.png]] | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/gifs/cnn_4_eye_strips_all_data.gif]] |


## Commentary on results
Experiments `15` and `16`: this time, when the CNN was trained on all of the data, it did great. Losses are low, accuracies are high and it predicted perfectly the corners where I was looking. However, even though I trained the network to predict all cells, it would always say that I'm looking at one of the corners, even when I was looking in the center, for example. The model trained on the 4x4 grid did manage to predict when I was looking at cell `7` too, though. Nevertheless, a big difference, which leads me to think that it did better because the network was trained on more data. Therefore, the **variety** and **size** of the dataset are **extremely important**.

# A break to sum it up

From the experiments done with the MLP and the CNN, so far I have concluded that the CNN does best in combination with the "eye strips". On each grid size (2x2, 3x3 and 4x4), it managed to predict the corners perfectly, even when I was distancing myself from the camera or tilting my head a little bit.

I'll continue on making some more experiments with CNN + eye strips and see how it does when I'm changing the architecture of the network.

# Tweaking the CNN (data = eye strips)

For the following experiments, I trained the CNN with all the images I had, split in 80% train data, 20% validation data.

## Experiment cnn_architecture_2

First, let's try to remove the second convolution layer:

```python
model = Sequential()
model.add(Conv2D(16, kernel_size=(3, 3),
                    input_shape=input_shape))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(ReLU())
# model.add(Conv2D(32, kernel_size=(3, 3))) - removed
# model.add(MaxPooling2D(pool_size=(2, 2))) - removed
# model.add(ReLU()) - removed
model.add(Flatten())
model.add(Dense(128, activation='relu'))
model.add(Dense(Config.grid_size * Config.grid_size, activation='softmax'))
```

| Experiment number | Experiment description | Grid size | Dataset size | Epochs | Optimizer | Learning rate | Batch size | Evolution graph | Predicting |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 17 | CNN architecture 2 | 3 | 2736 | 50 | Adam | 0.001 | 32 | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/graphs/model_17.png]] | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/gifs/cnn_3_eye_strips_architecture_2.gif]] |

This can't really predict the cell `2`, for some reason, compared to experiment `15`, which could. It sometimes says I'm looking at `1` when I'm looking at `2`.

## Experiment cnn_architecture_3

Let's try to increase the number of convolution filters from `16` to `32`:
```python
model = Sequential()
model.add(Conv2D(32, kernel_size=(3, 3),
                    input_shape=input_shape))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(ReLU())
model.add(Flatten())
model.add(Dense(128, activation='relu'))
model.add(Dense(Config.grid_size * Config.grid_size, activation='softmax'))
```

| Experiment number | Experiment description | Grid size | Dataset size | Epochs | Optimizer | Learning rate | Batch size | Evolution graph | Predicting |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 18 | CNN architecture 3 | 3 | 2736 | 50 | Adam | 0.001 | 32 | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/graphs/model_18.png]] | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/gifs/cnn_3_eye_strips_architecture_3.gif]] |

Experiment `18`: Increasing the number of filters helped the model to now be able to predict when I'm looking the at the cell `2` as well now. However, it still has some issues and sometimes says that I'm looking at `5` or `8` when I'm looking at `2`, but that's only when I tilt my head backwards.

# Experiment cnn_architecture_4

Further, I want to see what happens if I double the number of filters, from `32` to `64`, with just one layer:

```python
model = Sequential()
model.add(Conv2D(64, kernel_size=(3, 3),
                    input_shape=input_shape))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(ReLU())
model.add(Flatten())
model.add(Dense(128, activation='relu'))
model.add(Dense(Config.grid_size * Config.grid_size, activation='softmax'))
```

| Experiment number | Experiment description | Grid size | Dataset size | Epochs | Optimizer | Learning rate | Batch size | Evolution graph | Predicting |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 19 | CNN architecture 4 | 3 | 2736 | 50 | Adam | 0.001 | 32 | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/graphs/model_19.png]] | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/gifs/cnn_3_eye_strips_architecture_4.gif]] |
| 20 | CNN architecture 4 | 4 | 2736 | 50 | Adam | 0.001 | 32 | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/graphs/model_20.png]] | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/gifs/cnn_4_eye_strips_architecture_4.gif]] |

Experiment `19`: once again, increasing the number of filters helped. This time, the model predicted when I was looking at the corners (although not as precise as the previous models), but it was also able to predict when I was looking at cell `3`, a cell between two corners, and that's the first time the CNN managed to do this.

Experiment `20`: I tried this architecture on a grid of 4x4. It only worked to predict the corners and nothing else.

# Experiment cnn_architecture_5

I brought back the second layer of convolution, but this time I put 32 filters for the first and 64 for the second.

```python
model = Sequential()
model.add(Conv2D(32, kernel_size=(3, 3),
                    input_shape=input_shape))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(ReLU())
model.add(Conv2D(64, kernel_size=(3, 3)))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(ReLU())
model.add(Flatten())
model.add(Dense(128, activation='relu'))
model.add(Dense(Config.grid_size * Config.grid_size, activation='softmax'))
```

| Experiment number | Experiment description | Grid size | Dataset size | Epochs | Optimizer | Learning rate | Batch size | Evolution graph | Predicting |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 21 | CNN architecture 5 | 3 | 2736 | 50 | Adam | 0.001 | 32 | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/graphs/model_21.png]] | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/gifs/cnn_3_eye_strips_architecture_5.gif]] |

Experiment `21`: This was similar to the results from experiment `18`. When I'd look at cell `2`, it would say I'm looking at cell `5`, even if I'm not tilting my head backwards – but it's working ok for the other corners.

# Experiment cnn_architecture_6

I now doubled the number of filters for each convolution layer, hoping that it would help the network.

```python
model = Sequential()
model.add(Conv2D(64, kernel_size=(3, 3),
                    input_shape=input_shape))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(ReLU())
model.add(Conv2D(128, kernel_size=(3, 3)))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(ReLU())
model.add(Flatten())
model.add(Dense(128, activation='relu'))
model.add(Dense(Config.grid_size * Config.grid_size, activation='softmax'))
```

| Experiment number | Experiment description | Grid size | Dataset size | Epochs | Optimizer | Learning rate | Batch size | Evolution graph | Predicting |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 22 | CNN architecture 6 | 3 | 2736 | 50 | Adam | 0.001 | 32 | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/graphs/model_22.png]] | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/gifs/cnn_3_eye_strips_architecture_6.gif]] |

Experiment `22`: This is when I noticed something interesting. The corners worked fine. But when I was looking between any 2 corners, the network would still choose in most of the cases a corner. HOWEVER, it would have a difficult time doing so. It wasn't sure which corner to pick when I was looking in the middle, which is a good sign. It looks like doubling the number of filters helped in some way.

# Another break to sum it up

It looks like increasing the number of convolution filters helps the network predict better. I also think that if I were to train it with more data (and more diverse), it would do much better. Also, if the final objective would be to predict the cells, I think it would be better to choose the images at which the user was looking close to the center of that cell (conclusion drawn from experiment `21`).




# Switching predictions to regression

After experiment `22`, I thought it would be a good idea to try to predict where exactly the user is looking (coordinates `x` and `y` on the screen), then transform those coordinates to a grid cell.

## First CNN architecture for regression

I kept the same architecture as in experiment `22`, but I changed the last layer for regression. I am now predicting 2 values: coordinates `x` and `y`. I'm also evaluating the model by using MSE now.

```python
model = Sequential()
model.add(Conv2D(64, kernel_size=(3, 3),
                    input_shape=input_shape))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(ReLU())
model.add(Conv2D(128, kernel_size=(3, 3)))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(ReLU())
model.add(Flatten())
model.add(Dense(128, activation='relu'))
model.add(Dense(2, activation='linear'))
```

| Experiment number | Experiment description | Grid size | Dataset size | Epochs | Optimizer | Learning rate | Batch size | Evolution graph | Predicting |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 23 | CNN architecture 6, regression. | 3 | 2736 | 50 | Adam | 0.001 | 32 | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/graphs/model_23.png]] | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/gifs/cnn_3_eye_strips_architecture_6_regression.gif]] |
| 24 | CNN architecture 6, regression. Adam with decay. | 3 | 2736 | 100 | Adam, decay=0.0001 | 0.01 | 32 | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/graphs/model_23.png]] | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/gifs/cnn_3_eye_strips_architecture_6_regression.gif]] |
| 25 | CNN architecture 6, regression. Adam with decay. | 3 | 2736 | 100 | Adam, decay=0.0001  | 0.01 | 32 | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/graphs/model_23.png]] | [[https://github.com/sergiuiacob1/iClicker/blob/master/report/images/gifs/cnn_3_eye_strips_architecture_6_regression.gif]] |

Experiment `23`: At first, the predictions were chaotic. But I found out that I can find a "sweet spot" and, if I raise the laptop camera at the height of my eyes, I can actually predict much better each cell! This is the best result so far out of all the experiments.

Experiments `24` and `25`: I wanted to train this architecture better, so I trainer the network for 100 epochs. I started with a higher learning rate and added a decay, to slowly decrease it overtime, so the network would start learning more "subtle" differences. Learning rate update rule: `lr = initial_lr * (1 / (1 + decay * iteration))`. When holding the computer at the right angle and at the right height (compared to the eyes), it can predict where I'm looking, a little bit better than the rest of the models.

