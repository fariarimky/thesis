import os
from pathlib import Path


def generate_directory_tree(root_dir, output_file, max_files=10):
    """
    Generate directory tree and save to a text file.

    Args:
        root_dir (str/Path): The root directory to start from
        output_file (str): Path to the output text file
        max_files (int): Maximum number of files to display per directory
    """
    root_dir = Path(root_dir)  # Ensure root_dir is a Path object
    output_file = Path(output_file)  # Ensure output_file is a Path object

    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(f"Directory tree for: {root_dir}\n\n")
        _write_tree_to_file(root_dir, f, max_files, '', True)


def _write_tree_to_file(root, file_obj, max_files, indent, last):
    """
    Recursive helper function to write directory tree to file.
    """
    # Write current directory name
    if indent:
        file_obj.write(indent + ('└── ' if last else '├── ') + root.name + '/\n')
    else:
        file_obj.write(root.name + '/\n')

    # Update indentation for children
    new_indent = indent + ('    ' if last else '│   ')

    try:
        # Get all items and separate directories and files
        items = sorted(os.listdir(root))
        dirs = [d for d in items if (root / d).is_dir()]
        files = [f for f in items if not (root / f).is_dir()]

        # Write all directories first
        for i, d in enumerate(dirs):
            _write_tree_to_file(
                root / d,
                file_obj,
                max_files,
                new_indent,
                last=(i == len(dirs) - 1 and len(files) == 0)
            )

        # Write files (up to max_files)
        for i, f in enumerate(files[:max_files]):
            is_last = (i == len(files) - 1) or (i == max_files - 1 and len(files) > max_files)
            file_obj.write(new_indent + ('└── ' if is_last else '├── ') + f + '\n')

        # Write "more files" message if needed
        if len(files) > max_files:
            remaining = len(files) - max_files
            file_obj.write(new_indent + f'└── ... and {remaining} more files\n')

    except PermissionError:
        file_obj.write(new_indent + '└── [Permission denied]\n')


if __name__ == "__main__":
    import sys

    # Get directory from command line or use current directory
    if len(sys.argv) > 1:
        directory = sys.argv[1]
    else:
        directory = "/home/users0/haquefa/data"

    # Set output file path
    output_file = "/home/users0/haquefa/data/directory_tree.txt"

    print(f"Generating directory tree for: {directory}")
    print(f"Saving to: {output_file}")

    generate_directory_tree(directory, output_file)
    print("Done!")