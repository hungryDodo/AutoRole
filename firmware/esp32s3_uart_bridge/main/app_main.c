#include <stdio.h>
#include <string.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "driver/uart.h"
#include "driver/gpio.h"
#include "esp_log.h"

#define BRIDGE_UART_NUM UART_NUM_1
#define BRIDGE_TX_GPIO 17
#define BRIDGE_RX_GPIO 18
#define BRIDGE_BAUD 921600
#define BUF_SIZE 512

static const char *TAG = "UART_BRIDGE";

static void usb_to_uart_task(void *arg) {
    uint8_t buf[BUF_SIZE];
    while (1) {
        int c = getchar();
        if (c != EOF) {
            uint8_t b = (uint8_t)c;
            uart_write_bytes(BRIDGE_UART_NUM, (const char *)&b, 1);
        } else {
            vTaskDelay(pdMS_TO_TICKS(1));
        }
    }
}

static void uart_to_usb_task(void *arg) {
    uint8_t buf[BUF_SIZE];
    while (1) {
        int n = uart_read_bytes(BRIDGE_UART_NUM, buf, sizeof(buf), pdMS_TO_TICKS(10));
        if (n > 0) {
            fwrite(buf, 1, n, stdout);
            fflush(stdout);
        }
    }
}

void app_main(void) {
    ESP_LOGI(TAG, "BRIDGE_START uart=%d tx=%d rx=%d baud=%d", BRIDGE_UART_NUM, BRIDGE_TX_GPIO, BRIDGE_RX_GPIO, BRIDGE_BAUD);

    uart_config_t cfg = {
        .baud_rate = BRIDGE_BAUD,
        .data_bits = UART_DATA_8_BITS,
        .parity = UART_PARITY_DISABLE,
        .stop_bits = UART_STOP_BITS_1,
        .flow_ctrl = UART_HW_FLOWCTRL_DISABLE,
        .source_clk = UART_SCLK_DEFAULT,
    };

    ESP_ERROR_CHECK(uart_driver_install(BRIDGE_UART_NUM, 4096, 4096, 0, NULL, 0));
    ESP_ERROR_CHECK(uart_param_config(BRIDGE_UART_NUM, &cfg));
    ESP_ERROR_CHECK(uart_set_pin(BRIDGE_UART_NUM, BRIDGE_TX_GPIO, BRIDGE_RX_GPIO, UART_PIN_NO_CHANGE, UART_PIN_NO_CHANGE));

    xTaskCreatePinnedToCore(usb_to_uart_task, "usb_to_uart", 4096, NULL, 5, NULL, 0);
    xTaskCreatePinnedToCore(uart_to_usb_task, "uart_to_usb", 4096, NULL, 5, NULL, 1);
}
