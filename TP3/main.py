import os
import sys

# The repository root, for the `shared` helpers
sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))

from ej1 import Ej1  # noqa: E402
from ej2 import Ej2  # noqa: E402

#################################################################

def ej1():
    ej1 = Ej1()
    ej1.run()

#################################################################

def ej2():
    ej2 = Ej2()
    ej2.run()

#################################################################

if __name__ == "__main__":

    if len(sys.argv) != 2:
       print("Uso: python main.py <ejercicio>")
       sys.exit(1)

    choice = sys.argv[1]
  
    if choice == "1":
        ej1()
    elif choice == "2":
        ej2()
    else:
        print("Uso: python main.py <ejercicio>")

