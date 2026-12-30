idf_component_register(SRCS "main.c" "pie.S" "more.S" EMBED_FILES "huff.bin" "raw.bin" PRIV_REQUIRES esp_psram esp_timer spi_flash)
target_compile_options(${COMPONENT_LIB} PRIVATE $<$<COMPILE_LANGUAGE:C>:-O3 -ffast-math>)
