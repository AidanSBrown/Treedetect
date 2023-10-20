import argparse

# Define your functions
def train(tile, pics):
    # Implement functionality for function A
    print(f"Function A called with arguments: arg1={tile}, arg2={pics}")

def predict(tile, image, file):
    # Implement functionality for function B
    print(f"Function B called with arguments: arg1={tile}, arg2={image}, arg3={file}")

def main():
    parser = argparse.ArgumentParser(description='My CLI Tool')

    subparsers = parser.add_subparsers(title='Available commands', dest='command')

    # Subparser for command 'a'
    parser_a = subparsers.add_parser('train', help='Training a model off of images')
    parser_a.add_argument('arg1', type=int, help='Argument 1 (tile) for function A')
    parser_a.add_argument('arg2', type=str, help='Argument 2 (pics) for function A')

    # Subparser for command 'b'
    parser_b = subparsers.add_parser('b', help='Function B')
    parser_b.add_argument('arg1', type=float, help='Argument 1 (tile) for function B')
    parser_b.add_argument('arg2', type=str, help='Argument 2 (image) for function B')
    parser_b.add_argument('arg3', type=bool, help='Argument 3 (file) for function B')

    args = parser.parse_args()

    if args.command == 'a':
        train(args.tile, args.pics)
    elif args.command == 'b':
        predict(args.tile, args.image, args.file)

if __name__ == "__main__":
    main()
