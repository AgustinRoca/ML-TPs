import os

import cv2

DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Data')
method = cv2.TM_SQDIFF_NORMED

# Read the images from the file
large_image = cv2.imread(os.path.join(DATA_PATH, 'cow.jpg'))
# The rectangles are drawn on a copy, so that they don't change the next searches
marked_image = large_image.copy()

for name in ['vaca.jpg', 'pasto.jpg', 'cielo.jpg']:
    small_image = cv2.imread(os.path.join(DATA_PATH, name))
    result = cv2.matchTemplate(large_image, small_image, method)

    # We want the minimum squared difference
    mn, _, mnLoc, _ = cv2.minMaxLoc(result)

    # Draw the rectangle:
    # Extract the coordinates of our best match
    MPx, MPy = mnLoc

    # Step 2: Get the size of the template. This is the same size as the match.
    trows, tcols = small_image.shape[:2]

    # Step 3: Draw the rectangle on the copy
    cv2.rectangle(marked_image, (MPx, MPy), (MPx + tcols, MPy + trows), (0, 0, 255), 2)
    print(f'{name}: best match at {mnLoc} (squared difference {mn})')

# Save the image with the rectangles around the matches (Data/marked_cow.jpg is an earlier result)
cv2.imwrite('out_marked_cow.jpg', marked_image)
