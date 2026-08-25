import os
from pathlib import Path


def delete_previous_output(directory, output_list):

    for output_image in output_list:
        if output_image in os.listdir(directory): os.remove(os.path.join(directory, output_image))

def list_data_in_directory(directory):

    image_files = []
    all_files = os.listdir(directory)

    for file in all_files:
        if os.path.isfile(Path(directory, file)):
            image_files.append(file)

    return image_files