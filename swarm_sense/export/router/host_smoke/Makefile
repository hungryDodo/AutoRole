CC = gcc
CFLAGS = -Wall -Wextra -std=c99 -I..
LDFLAGS =

TARGET = test_margin_router
SRCS = test_margin_router.c ../margin_router.c

all: $(TARGET)

$(TARGET): $(SRCS)
	$(CC) $(CFLAGS) -o $@ test_margin_router.c ../margin_router.c $(LDFLAGS)

test: $(TARGET)
	./$(TARGET)

clean:
	rm -f $(TARGET)

.PHONY: all test clean
