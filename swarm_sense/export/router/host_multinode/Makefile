CC = gcc
CFLAGS = -Wall -Wextra -std=c99 -I..
TARGET = multinode_smoke
SRCS = multinode_smoke.c ../margin_router.c

all: $(TARGET)

$(TARGET):
	$(CC) $(CFLAGS) -o $(TARGET) $(SRCS)

test: $(TARGET)
	./$(TARGET)

clean:
	rm -f $(TARGET)

.PHONY: all test clean