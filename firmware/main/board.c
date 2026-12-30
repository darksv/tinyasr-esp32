#include "board.h"
#include "driver/gpio.h"
#include "driver/i2c_master.h"
#include "driver/i2s_std.h"
#include "driver/spi_master.h"
#include "esp_codec_dev.h"
#include "esp_codec_dev_defaults.h"
#include "esp_lcd_co5300.h"
#include "esp_lcd_panel_io.h"
#include "esp_lcd_panel_ops.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"

static const co5300_lcd_init_cmd_t COMMANDS[] = {
    {0xFE, (uint8_t[]){0x20}, 1, 0}, {0x19, (uint8_t[]){0x10}, 1, 0}, {0x1C, (uint8_t[]){0xA0}, 1, 0},
    {0xFE, (uint8_t[]){0x00}, 1, 0}, {0xC4, (uint8_t[]){0x80}, 1, 0}, {0x3A, (uint8_t[]){0x55}, 1, 0},
    {0x35, (uint8_t[]){0x00}, 1, 0}, {0x53, (uint8_t[]){0x20}, 1, 0}, {0x51, (uint8_t[]){0xFF}, 1, 0},
    {0x63, (uint8_t[]){0xFF}, 1, 0}, {0x2A, (uint8_t[]){0x00, 0x06, 0x01, 0xD7}, 4, 0},
    {0x2B, (uint8_t[]){0x00, 0x00, 0x01, 0xD1}, 4, 600}, {0x11, NULL, 0, 600}, {0x29, NULL, 0, 0},
};
static esp_lcd_panel_handle_t panel;
static esp_codec_dev_handle_t mic;
static SemaphoreHandle_t sent, screen;

static bool IRAM_ATTR on_sent(esp_lcd_panel_io_handle_t io, esp_lcd_panel_io_event_data_t *data, void *ctx) {
    BaseType_t woken = pdFALSE;
    xSemaphoreGiveFromISR(sent, &woken);
    return woken;
}
#define TRY(x, what) if ((x) != ESP_OK) return what
static const char *display(void) {
    sent = xSemaphoreCreateBinary(); screen = xSemaphoreCreateMutex();
    const spi_bus_config_t bus = CO5300_PANEL_BUS_QSPI_CONFIG(GPIO_NUM_38, GPIO_NUM_4, GPIO_NUM_5, GPIO_NUM_6, GPIO_NUM_7, 466 * 16 * 2);
    TRY(spi_bus_initialize(SPI2_HOST, &bus, SPI_DMA_CH_AUTO), "display bus");
    esp_lcd_panel_io_handle_t io;
    const esp_lcd_panel_io_spi_config_t ioc = CO5300_PANEL_IO_QSPI_CONFIG(GPIO_NUM_12, on_sent, NULL);
    TRY(esp_lcd_new_panel_io_spi((esp_lcd_spi_bus_handle_t)SPI2_HOST, &ioc, &io), "display io");
    co5300_vendor_config_t vendor = {.init_cmds = COMMANDS, .init_cmds_size = sizeof COMMANDS / sizeof *COMMANDS, .flags = {.use_qspi_interface = 1}};
    const esp_lcd_panel_dev_config_t cfg = {.reset_gpio_num = GPIO_NUM_1, .rgb_ele_order = LCD_RGB_ELEMENT_ORDER_RGB, .bits_per_pixel = 16, .vendor_config = &vendor};
    TRY(esp_lcd_new_panel_co5300(io, &cfg, &panel), "display");
    esp_lcd_panel_set_gap(panel, 6, 0);
    TRY(esp_lcd_panel_reset(panel), "display reset");
    TRY(esp_lcd_panel_init(panel), "display init");
    TRY(esp_lcd_panel_disp_on_off(panel, true), "display on");
    return NULL;
}
static const char *microphone(void) {
    i2c_master_bus_handle_t i2c;
    const i2c_master_bus_config_t ic = {.i2c_port = I2C_NUM_1, .sda_io_num = GPIO_NUM_15, .scl_io_num = GPIO_NUM_14, .clk_source = I2C_CLK_SRC_DEFAULT, .glitch_ignore_cnt = 7, .flags = {.enable_internal_pullup = true}};
    TRY(i2c_new_master_bus(&ic, &i2c), "I2C");
    i2s_chan_handle_t rx;
    const i2s_chan_config_t cc = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_0, I2S_ROLE_MASTER);
    TRY(i2s_new_channel(&cc, NULL, &rx), "I2S");
    const i2s_std_config_t sc = {
        .clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(16000),
        .slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_16BIT, I2S_SLOT_MODE_MONO),
        .gpio_cfg = {.mclk = GPIO_NUM_16, .bclk = GPIO_NUM_9, .ws = GPIO_NUM_45, .dout = GPIO_NUM_NC, .din = GPIO_NUM_10},
    };
    TRY(i2s_channel_init_std_mode(rx, &sc), "I2S mode");
    TRY(i2s_channel_enable(rx), "I2S start");
    audio_codec_i2s_cfg_t data = {.port = I2S_NUM_0, .rx_handle = rx};
    audio_codec_i2c_cfg_t ctrl = {.port = I2C_NUM_1, .addr = ES7210_CODEC_DEFAULT_ADDR, .bus_handle = i2c};
    es7210_codec_cfg_t es = {.ctrl_if = audio_codec_new_i2c_ctrl(&ctrl)};
    esp_codec_dev_cfg_t dev = {.dev_type = ESP_CODEC_DEV_TYPE_IN, .codec_if = es7210_codec_new(&es), .data_if = audio_codec_new_i2s_data(&data)};
    if (!dev.codec_if || !dev.data_if || !(mic = esp_codec_dev_new(&dev))) return "microphone ES7210";
#ifdef RECORD
    esp_codec_dev_sample_info_t fs = {.sample_rate = 16000, .channel = 2, .bits_per_sample = 16};
#else
    esp_codec_dev_sample_info_t fs = {.sample_rate = 16000, .channel = 1, .bits_per_sample = 16};
#endif
    TRY(esp_codec_dev_open(mic, &fs), "microphone");
    esp_codec_dev_set_in_gain(mic, 30.0f);
    return NULL;
}
const char *board_init(void) {
    const char *e = display();
    return e ? e : microphone();
}
#ifdef RECORD
// the first half from one microphone, then the other one
int board_microphone(int16_t *x, int n) {
    static int16_t both[1024];
    static int chunks;
    if (!mic || esp_codec_dev_read(mic, both, n * 4) != ESP_OK) return 0;
    for (int i = 0; i < n; i++) x[i] = both[2 * i + (chunks >= 548)];
    chunks++;
    return 1;
}
#else
int board_microphone(int16_t *x, int n) { return mic && esp_codec_dev_read(mic, x, n * 2) == ESP_OK; }
#endif
void board_draw(int x0, int y0, int x1, int y1, const uint16_t *pixels) {
    if (panel && esp_lcd_panel_draw_bitmap(panel, x0, y0, x1, y1, pixels) == ESP_OK) xSemaphoreTake(sent, pdMS_TO_TICKS(200));
}
void board_screen(int take) { if (take) xSemaphoreTake(screen, portMAX_DELAY); else xSemaphoreGive(screen); }
