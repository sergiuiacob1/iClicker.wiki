# Getting data

1. From a total of `2575`, I only selected `663` images in which I was looking at the 4 corners of the screen:
    <p align="center">
      <img src="https://github.com/sergiuiacob1/iClicker/blob/master/report/images/extracted_face_original.png" />
    </p>
2. I then used `dlib`'s face detector to detect the face in each image. If no face was detected, the image was discarded.
    <p align="center">
      <img src="https://github.com/sergiuiacob1/iClicker/blob/master/report/images/extracted_face.png" />
    </p>
3. Every face was resized to a fixed size of `200px`x`200px`
4. Finally, I saved these as gray images, normalised, with values between [0, 1]:
    <p align="center">
      <img src="https://github.com/sergiuiacob1/iClicker/blob/master/report/images/extracted_face_gray.png" />
    </p>
6. Label each image with an array like `[0, 0, 1, 0]` corresponding to the corners: upper-left, upper-right, lower-left, lower-right. A value of `1` means that that's where the user was looking.

Code for extracting the face from a cv2_image:
```python
def extract_face(cv2_image):
    """Returns the face part extracted from the image"""
    global stuff_was_initialized, face_detector
    if stuff_was_initialized == False:
        initialize_stuff()

    gray_image = Utils.convert_to_gray_image(cv2_image)
    rects = face_detector(gray_image, 0)
    if len(rects) > 0:
        # only for the first face found
        (x, y, w, h) = face_utils.rect_to_bb(rects[0])
        return cv2_image[y:y+h, x:x+w]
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
After fixing a normalisation bug (due to which the network did NOT learn at all), these are the results after 100 epochs: accuracy of `100%` for predicting where the user is looking on a 2x2 grid, categorical crossentropy loss: `4.1517e-07`, which is really good.
