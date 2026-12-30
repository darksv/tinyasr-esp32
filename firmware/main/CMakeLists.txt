idf_component_register(SRCS "main.c" "kernels_esp.c" "pie.S" "../../src/encoder.c" INCLUDE_DIRS "../../src"
    EMBED_FILES "test.bin" PRIV_REQUIRES esp_psram esp_timer spi_flash esp_partition)
target_compile_options(${COMPONENT_LIB} PRIVATE $<$<COMPILE_LANGUAGE:C>:-O3 -ffast-math -fno-strict-aliasing -DENCODER_TIMES>)
