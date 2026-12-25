/*
 * Copyright 1993-2010 NVIDIA Corporation.  All rights reserved.
 *
 * NVIDIA Corporation and its licensors retain all intellectual property and
 * proprietary rights in and to this software and related documentation.
 * Any use, reproduction, disclosure, or distribution of this software
 * and related documentation without an express license agreement from
 * NVIDIA Corporation is strictly prohibited.
 *
 * Please refer to the applicable NVIDIA end user license agreement (EULA)
 * associated with this source code for terms and conditions that govern
 * your use of this NVIDIA software.
 *
 */


#ifndef __CPU_BITMAP_H__
#define __CPU_BITMAP_H__

#include <stdio.h>
#include <stdlib.h>

#ifndef CUDA_BY_EXAMPLE_HEADLESS
#include "gl_helper.h"
#endif

static inline const char* cpu_bitmap_getenv( const char *name ) {
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4996)
    const char *val = getenv( name );
#pragma warning(pop)
    return val;
#else
    return getenv( name );
#endif
}

static inline void cpu_bitmap_write_ppm( const char *filename,
                                         const unsigned char *rgba,
                                         int width, int height ) {
    FILE *fp = NULL;
#ifdef _MSC_VER
    if (fopen_s( &fp, filename, "wb" ) != 0) fp = NULL;
#else
    fp = fopen( filename, "wb" );
#endif
    if (!fp) {
        fprintf( stderr, "Failed to open %s for writing\n", filename );
        return;
    }
    fprintf( fp, "P6\n%d %d\n255\n", width, height );
    // OpenGL glDrawPixels draws row 0 at the bottom; flip vertically for standard top-down PPM.
    for (int y = height - 1; y >= 0; --y) {
        for (int x = 0; x < width; ++x) {
            const unsigned char *px = rgba + ((size_t)y * width + x) * 4;
            unsigned char rgb[3] = { px[0], px[1], px[2] };
            fwrite( rgb, 1, 3, fp );
        }
    }
    fclose( fp );
    printf( "Saved image to %s (%dx%d)\n", filename, width, height );
}

struct CPUBitmap {
    unsigned char    *pixels;
    int     x, y;
    void    *dataBlock;
    void (*bitmapExit)(void*);

    CPUBitmap( int width, int height, void *d = NULL ) {
        pixels = new unsigned char[(size_t)width * height * 4];
        x = width;
        y = height;
        dataBlock = d;
        bitmapExit = NULL;
    }

    ~CPUBitmap() {
        delete [] pixels;
    }

    unsigned char* get_ptr( void ) const   { return pixels; }
    long image_size( void ) const { return x * y * 4; }

    void display_and_exit( void(*e)(void*) = NULL ) {
        bitmapExit = e;
        const char *outPath = cpu_bitmap_getenv( "CUDA_EXAMPLE_OUTPUT" );
#ifdef CUDA_BY_EXAMPLE_HEADLESS
        if (!outPath || outPath[0] == '\0')
            outPath = "output.ppm";
        cpu_bitmap_write_ppm( outPath, pixels, x, y );
        if (dataBlock != NULL && bitmapExit != NULL)
            bitmapExit( dataBlock );
        return;
#else
        if (outPath && outPath[0] != '\0') {
            cpu_bitmap_write_ppm( outPath, pixels, x, y );
            if (dataBlock != NULL && bitmapExit != NULL)
                bitmapExit( dataBlock );
            return;
        }
        CPUBitmap**   bitmap = get_bitmap_ptr();
        *bitmap = this;
        // a bug in the Windows GLUT implementation prevents us from
        // passing zero arguments to glutInit()
        int c=1;
        char dummy_arg[] = "";
        char* dummy = dummy_arg;
        glutInit( &c, &dummy );
        glutInitDisplayMode( GLUT_SINGLE | GLUT_RGBA );
        glutInitWindowSize( x, y );
        glutCreateWindow( "bitmap" );
        glutKeyboardFunc(Key);
        glutDisplayFunc(Draw);
        glutMainLoop();
#endif
    }

#ifndef CUDA_BY_EXAMPLE_HEADLESS
     // static method used for glut callbacks
    static CPUBitmap** get_bitmap_ptr( void ) {
        static CPUBitmap   *gBitmap;
        return &gBitmap;
    }

   // static method used for glut callbacks
    static void Key(unsigned char key, int x, int y) {
        switch (key) {
            case 27:
                CPUBitmap*   bitmap = *(get_bitmap_ptr());
                if (bitmap->dataBlock != NULL && bitmap->bitmapExit != NULL)
                    bitmap->bitmapExit( bitmap->dataBlock );
                exit(0);
        }
    }

    // static method used for glut callbacks
    static void Draw( void ) {
        CPUBitmap*   bitmap = *(get_bitmap_ptr());
        glClearColor( 0.0, 0.0, 0.0, 1.0 );
        glClear( GL_COLOR_BUFFER_BIT );
        glDrawPixels( bitmap->x, bitmap->y, GL_RGBA, GL_UNSIGNED_BYTE, bitmap->pixels );
        glFlush();
    }
#endif
};

#endif  // __CPU_BITMAP_H__
