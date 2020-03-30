# Getting data

1. From a total of `2575`, I only selected `663` images in which I was looking at the 4 corners of the screen:
    <p align="center">
      <img src="https://github.com/sergiuiacob1/iClicker/blob/master/report/images/eye_strip_original.png" />
    </p>
2. I then used `dlib`'s face detector to detect the face in each image. If no face was detected, the image was discarded.
3. Using `dlib`, I detected where the eyes are and I extracted the "strip" that contains both eyes:
    <p align="center">
      <img src="https://github.com/sergiuiacob1/iClicker/blob/master/report/images/eye_strip.png" />
    </p>
4. I then went a little bit more outside of the bounding box, to capture more detail:
    <p align="center">
      <img src="https://github.com/sergiuiacob1/iClicker/blob/master/report/images/eye_strip_extended.png" />
    </p>
    On average, these images were 143 pixels by 28 pixels. I need all of them to have the same size, so I resized all of them to (143, 28) pixels.
5. Finally, I saved these as gray images, normalised, with values between [0, 1]:
    <p align="center">
      <img src="https://github.com/sergiuiacob1/iClicker/blob/master/report/images/eye_strip_extended_gray.png" />
    </p>
6. Label each image with an array like `[0, 0, 1, 0]` corresponding to the corners: upper-left, upper-right, lower-left, lower-right. A value of `1` means that that's where the user was looking.

Code:
```python
def extract_eye_strip(cv2_image):
    """Returns a horizontal image containing the two eyes extracted from the image"""
    global stuff_was_initialized, face_detector, face_predictor
    if stuff_was_initialized == False:
        initialize_stuff()

    gray_image = Utils.convert_to_gray_image(cv2_image)
    rects = face_detector(gray_image, 0)
    if len(rects) > 0:
        # only for the first face found
        shape = face_predictor(gray_image, rects[0])
        shape = face_utils.shape_to_np(shape)
        (left_eye_start,
         left_eye_end) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
        (right_eye_start,
            right_eye_end) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]
        # get the contour
        start, end = min(left_eye_start, right_eye_start), max(left_eye_end, right_eye_end)
        strip = shape[start:end]
        # get the upper left point, lower right point
        start = [min(strip, key = lambda x: x[0])[0], min(strip, key = lambda x: x[1])[1]]
        end = [max(strip, key = lambda x: x[0])[0], max(strip, key = lambda x: x[1])[1]]
        # go a little outside the bounding box, to capture more details
        distance = (end[0] - start[0], end[1] - start[1])
        # 20 percent more details on the X axis, 60% more details on the Y axis
        percents = [20, 60]
        for i in range (0, 2):
            start[i] -= int(percents[i]/100 * distance[i])
            end[i] += int(percents[i]/100 * distance[i])
        return cv2_image[start[1]:end[1], start[0]:end[0]]
    return None
```

# Training the CNN

This is what the CNN architecture looks like:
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
model.add(Dense(4, activation='softmax'))
# optimizer used
opt = Adam()
```

# Results
Results after 500 epochs: accuracy of `0.2685`, categorical crossentropy loss: 11.7908.
The accuracy **did not** improve from epoch to epoch. The CNN didn't learn at all.
After looking at some tips [here](https://stats.stackexchange.com/questions/352036/what-should-i-do-when-my-neural-network-doesnt-learn), I tried to train the CNN on only one instance. The CNN was still not learning (for a single instance!) so that led me to verify again the train data.

### UPDATE
My script had a bug. The data wasn't normalised and the CNN was trying to learn on values between `[0, 255]`. After fixing the normalisation, the accuracy on a 2x2 grid is `100%`, with a categorical crossentropy loss of `1.6098e-05` after `100` epochs, with the same architecture.
